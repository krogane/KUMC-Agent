"""Opt-in local bridge. No listener on TCP and no activation from environment variables."""
from __future__ import annotations

import asyncio
import ctypes
from functools import wraps
import json
import math
import os
from pathlib import Path
import re
import socket
import signal
import stat
import struct
import sys
import time

from kumc_agent.features.indexing.paths import IndexSnapshotResolver
from kumc_agent.runtime.maintenance import MaintenanceGate


def require(condition):
    if not condition:
        raise RuntimeError("unconfirmed state")


def peer_uid(sock):
    if sys.platform == "linux":
        return struct.unpack("3i", sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))[1]
    if sys.platform == "darwin":
        uid, gid = ctypes.c_uint(), ctypes.c_uint()
        require(ctypes.CDLL(None).getpeereid(sock.fileno(), ctypes.byref(uid), ctypes.byref(gid)) == 0)
        return uid.value
    raise RuntimeError("peer identity unavailable")


def singleton_pairs(pairs):
    d = dict(pairs)
    require(len(d) == len(pairs))
    return d


class ManagedGate(MaintenanceGate):
    """Separate warmup from accepting user work and launching scheduled jobs."""

    def __init__(self, directory: Path, revision, generation, instance, manifest):
        super().__init__()
        for label, n in ((revision, 40), (generation, 32), (instance, 32), (manifest, 64)):
            require(type(label) is str and re.fullmatch("[a-f0-9]+", label) and len(label) == n)
        require(directory.resolve(strict=True) == directory)
        st = directory.lstat()
        require(stat.S_ISDIR(st.st_mode) and st.st_uid == os.getuid() and stat.S_IMODE(st.st_mode) == 0o700)
        self.directory_id = st
        self.path = directory / "control.sock"
        require(len(os.fsencode(self.path)) < 104)
        self._stop = asyncio.Event()
        self._drain_confirmed = False
        self.revision, self.generation, self.instance = revision, generation, instance
        self.manifest = manifest
        self.seq = 0
        self._verified = []
        self._serial = asyncio.Lock()
        self._live = asyncio.Event()
        self._bound = False
        self._loops = []
        self.server = None
        self.pulse = None

    def check_directory(self):
        directory = self.path.parent
        st = directory.lstat()
        require(os.path.samestat(self.directory_id, st) and directory.resolve(strict=True) == directory)
        require(st.st_uid == os.getuid() and stat.S_IMODE(st.st_mode) == 0o700)

    def preflight(self, config):
        self.check_directory()
        require(not os.path.lexists(self.path))
        require(not os.path.lexists(config.base_dir / "configs/ops/search_canary.yaml"))
        self.resolver = IndexSnapshotResolver(index_root=config.app.index_dir)
        require(self.index_ok())

    def close(self):
        super().close()
        if self.failed:
            self._stop.set()

    def _terminate(self):
        self.close()
        self._stop.set()

    async def serve(self, client, token):
        """Wait for an explicit stop. A drained client remains observable until then."""
        loop = asyncio.get_running_loop()
        loop.add_signal_handler(signal.SIGTERM, self._terminate)
        try:
            async with client:
                session = asyncio.create_task(client.start(token))
                stopped = asyncio.create_task(self._stop.wait())
                try:
                    await asyncio.wait((session, stopped), return_when=asyncio.FIRST_COMPLETED)
                    require(not session.done() and not self.failed and self._drain_confirmed)
                    require(self.pending == 0 and self.rag()[2])
                finally:
                    self.close()
                    stopped.cancel()
                    session.cancel()
                    await asyncio.gather(session, stopped, return_exceptions=True)
                    await self.shutdown()
        finally:
            loop.remove_signal_handler(signal.SIGTERM)

    async def connect(self, client, context):
        require(not self._stop.is_set())
        if self._bound:
            require(self.client is client and self.context is context)
            return False
        self.client, self.context = client, context
        self._bound = True
        self.preflight(context.config)
        sock = socket.socket(socket.AF_UNIX)
        try:
            sock.bind(str(self.path))  # Never unlink a pre-existing endpoint.
            self.socket_id = self.path.lstat()
            self.path.chmod(0o600)
            self.server = await asyncio.start_unix_server(self._handle, sock=sock, limit=1024)
        except BaseException:
            sock.close()
            self.fail()
            raise
        self.last_turn = time.monotonic()
        self.pulse = asyncio.create_task(self._pulse())
        self.activate()  # Only initialization may proceed until release.
        return True

    async def _pulse(self):
        while True:
            await asyncio.sleep(1)
            self.last_turn = time.monotonic()
            try:
                self.check_socket()
                require(self.server.is_serving() and not self.canary_present())
            except Exception:
                self.fail()
                return

    def check_socket(self):
        self.check_directory()
        st = self.path.lstat()
        require(os.path.samestat(self.socket_id, st) and stat.S_ISSOCK(st.st_mode))
        require(st.st_uid == os.getuid() and stat.S_IMODE(st.st_mode) == 0o600)

    def canary_present(self):
        return os.path.lexists(self.context.config.base_dir / "configs/ops/search_canary.yaml")

    def index_ok(self):
        try:
            p = self.resolver.current_pointer
            if p.is_symlink() or p.resolve() != p or not p.is_file():
                return False
            s = self.resolver.resolve_pointer(p)
            return bool(s and not s.is_legacy and s.manifest_sha256 == self.manifest)
        except (OSError, ValueError, KeyError, TypeError):
            return False

    def ingress(self, fn):
        admitted = super().ingress(fn)

        @wraps(fn)
        async def gated(*args, **kwargs):
            if self._live.is_set() and self.accepting:
                return await admitted(*args, **kwargs)

        return gated

    def supervise(self, coro, *, enabled):
        started = False

        async def parked():
            nonlocal started
            await self._live.wait()
            if self.accepting:
                started = True
                await coro

        job = super().supervise(parked(), enabled=enabled)
        job.add_done_callback(lambda _: None if started else coro.close())
        self._loops.append((job, enabled))
        return job

    def rag(self):
        w = self.context.rag_worker
        cfg = self.context.config.integrations.openclaw
        required = cfg.enabled and cfg.rag_worker_enabled
        require((w is not None) == bool(required))
        if w is None:
            return False, False, True
        return w.maintenance_activity()

    def status(self):
        keep = self.client.ws._keep_alive
        require(keep is not None and keep.is_alive())
        interval, latency, ack = keep.interval, keep.latency, keep._last_ack
        require(all(type(n) in (int, float) and math.isfinite(n) and n >= 0 for n in (interval, ack)))
        require(type(latency) in (float, int) and latency >= 0)
        has_ack = math.isfinite(latency)
        require(0 < interval <= 120)
        age = time.perf_counter() - ack
        require(age >= 0)
        used, alive, idle = self.rag()
        require(all(type(x) is bool for x in (used, alive, idle)))
        require(not self.canary_present() and not self.pulse.done())
        loops_ok = len(self._loops) == 2 and all(not enabled or not t.done() for t, enabled in self._loops)
        return dict(generation=self.generation, instance=self.instance, revision=self.revision,
                    sample=self.seq, ingress_closed=not (self._live.is_set() and self.ready and self.accepting),
                    jobs_parked=not self._live.is_set() or not self.accepting, initialized=self.ready and
                    not self.failed and loops_ok, discord_ready=self.client.is_ready() and has_ack,
                    loop_age=time.monotonic() - self.last_turn, ack_age=age, interval=interval,
                    index_ready=self.index_ok(), rag_used=used, rag_responding=alive,
                    drained=self.pending == 0 and idle, draining=self.state == "draining",
                    failed=self.failed)

    @staticmethod
    def _qualified(s):
        return (s["initialized"] and s["drained"] and s["index_ready"] and s["discord_ready"] is True
                and 0 <= s["loop_age"] <= 30 and s["ack_age"] <= 2 * s["interval"]
                and (not s["rag_used"] or s["rag_responding"]))

    async def dispatch(self, d):
        require(not self._stop.is_set())
        try:
            self.check_socket()
        except Exception:
            self.fail()
            raise
        require(set(d) == {"op", "generation", "instance", "revision", "seq"})
        require(d["generation"] == self.generation and d["instance"] == self.instance
                and d["revision"] == self.revision and type(d["seq"]) is int)
        op = d["op"]
        if op == "sync":
            require(d["seq"] == 0 and self._live.is_set() and self.accepting and self.ready)
            return self.status()  # No action, sample increment, or health credit.
        require(d["seq"] == self.seq + 1)
        require(op in ("observe", "drain", "release"))
        self.seq += 1
        if op == "drain":
            require(await self.drain(55))
            deadline = time.monotonic() + 2
            while not self.rag()[2] and time.monotonic() < deadline:
                await asyncio.sleep(0.05)
            require(self.rag()[2])
            self._drain_confirmed = True
        try:
            s = self.status()
            qualified = self._qualified(s)
        except Exception:
            self._verified.clear()
            raise
        if not qualified:
            self._verified.clear()
        elif op == "observe" and not self._live.is_set():
            now = time.monotonic()
            if not self._verified or now - self._verified[-1] > 15:
                self._verified = [now]
            elif now - self._verified[-1] >= 8:
                self._verified = (self._verified + [now])[-3:]
        if op == "release":
            require(len(self._verified) == 3 and time.monotonic() - self._verified[-1] <= 5)
            require(not self._live.is_set() and self.accepting and qualified)
            s.update(ingress_closed=False, jobs_parked=False)
            self._live.set()
        return s

    async def _request(self, reader, writer):
        require(peer_uid(writer.get_extra_info("socket")) == os.getuid())
        raw = await asyncio.wait_for(reader.readline(), 1)
        require(len(raw) <= 512 and raw.endswith(b"\n"))
        data = json.loads(raw, object_pairs_hook=singleton_pairs)
        require(type(data) is dict)
        async with self._serial:
            return await self.dispatch(data)

    async def _handle(self, reader, writer):
        try:
            try:
                answer = await self._request(reader, writer)
            except Exception:
                answer = {"refused": True}
            writer.write(json.dumps(answer, allow_nan=False).encode() + b"\n")
            await asyncio.wait_for(writer.drain(), 1)
        except Exception:
            # A lost acknowledgement is ambiguous. Never send a second reply.
            pass
        finally:
            writer.close()

    async def shutdown(self):
        self.close()
        if self.pulse:
            self.pulse.cancel()
            await asyncio.gather(self.pulse, return_exceptions=True)
        if self.server:
            self.server.close()
            await self.server.wait_closed()
            try:
                self.check_socket()
            except (OSError, RuntimeError):
                pass  # Never remove a replacement path.
            else:
                self.path.unlink()
        for task, _ in self._loops:
            task.cancel()
        await asyncio.gather(*(t for t, _ in self._loops), return_exceptions=True)
