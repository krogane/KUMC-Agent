from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import socket
import threading
from types import TracebackType
import uuid

import fcntl


class IndexingLockedError(RuntimeError):
    pass


class IndexingLeaseLostError(RuntimeError):
    pass


class FileIndexingLease:
    """Cross-process file lease with owner checks and a heartbeat."""

    def __init__(
        self,
        *,
        path: Path,
        run_id: str,
        ttl_seconds: int,
        heartbeat_seconds: int,
    ) -> None:
        self._path = Path(path)
        self._run_id = run_id
        self._ttl = timedelta(seconds=max(30, int(ttl_seconds)))
        self._heartbeat_seconds = max(
            1,
            min(int(heartbeat_seconds), max(1, int(self._ttl.total_seconds()) // 3)),
        )
        self._token = uuid.uuid4().hex
        self._guard_path = self._path.with_name(f"{self._path.name}.guard")
        self._guard_fd: int | None = None
        self._stop = threading.Event()
        self._lost = threading.Event()
        self._heartbeat_thread: threading.Thread | None = None
        self._acquired = False

    @property
    def run_id(self) -> str:
        return self._run_id

    @property
    def path(self) -> Path:
        return self._path

    def acquire(self) -> FileIndexingLease:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._acquire_process_guard()
        try:
            for attempt in range(2):
                payload = self._new_payload()
                flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
                try:
                    fd = os.open(str(self._path), flags, 0o600)
                except FileExistsError:
                    if attempt == 0 and self._clear_stale_lock():
                        continue
                    owner = self._read_payload()
                    owner_run = str(owner.get("run_id") or "unknown")
                    raise IndexingLockedError(
                        f"Index build lock is already held by run_id={owner_run}"
                    )
                with os.fdopen(fd, "w", encoding="utf-8") as fw:
                    json.dump(payload, fw, ensure_ascii=False, separators=(",", ":"))
                    fw.flush()
                    os.fsync(fw.fileno())
                self._acquired = True
                self._start_heartbeat()
                return self
            raise IndexingLockedError("Unable to acquire the index build lock")
        except BaseException:
            self.release()
            raise

    def assert_owned(self) -> None:
        if not self._acquired or self._lost.is_set():
            raise IndexingLeaseLostError("Index build lease was lost")
        payload = self._read_payload()
        if str(payload.get("token") or "") != self._token:
            self._lost.set()
            raise IndexingLeaseLostError("Index build lease owner changed")

    def release(self) -> None:
        self._stop.set()
        if self._heartbeat_thread is not None:
            if self._heartbeat_thread.is_alive():
                self._heartbeat_thread.join(timeout=2.0)
            self._heartbeat_thread = None
        if not self._acquired:
            self._release_process_guard()
            return
        try:
            payload = self._read_payload()
            if str(payload.get("token") or "") == self._token:
                self._path.unlink(missing_ok=True)
        finally:
            self._acquired = False
            self._release_process_guard()

    def __enter__(self) -> FileIndexingLease:
        return self.acquire()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.release()

    def _new_payload(self) -> dict[str, object]:
        now = datetime.now(timezone.utc).isoformat()
        return {
            "schema_version": 1,
            "run_id": self._run_id,
            "token": self._token,
            "pid": os.getpid(),
            "host": socket.gethostname(),
            "created_at": now,
            "heartbeat_at": now,
        }

    def _acquire_process_guard(self) -> None:
        fd = os.open(str(self._guard_path), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            os.close(fd)
            owner = self._read_payload()
            owner_run = str(owner.get("run_id") or "unknown")
            raise IndexingLockedError(
                f"Index build lock is already held by run_id={owner_run}"
            ) from exc
        except BaseException:
            os.close(fd)
            raise
        self._guard_fd = fd

    def _release_process_guard(self) -> None:
        fd = self._guard_fd
        self._guard_fd = None
        if fd is None:
            return
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

    def _start_heartbeat(self) -> None:
        self._heartbeat_thread = threading.Thread(
            target=self._heartbeat_loop,
            name="index-build-lease-heartbeat",
            daemon=True,
        )
        self._heartbeat_thread.start()

    def _heartbeat_loop(self) -> None:
        while not self._stop.wait(self._heartbeat_seconds):
            if not self._refresh():
                self._lost.set()
                return

    def _refresh(self) -> bool:
        payload = self._read_payload()
        if str(payload.get("token") or "") != self._token:
            return False
        payload["heartbeat_at"] = datetime.now(timezone.utc).isoformat()
        tmp = self._path.with_name(f".{self._path.name}.{self._token}.tmp")
        try:
            with tmp.open("w", encoding="utf-8") as fw:
                json.dump(payload, fw, ensure_ascii=False, separators=(",", ":"))
                fw.flush()
                os.fsync(fw.fileno())
            current = self._read_payload()
            if str(current.get("token") or "") != self._token:
                return False
            os.replace(tmp, self._path)
            return True
        except Exception:
            return False
        finally:
            tmp.unlink(missing_ok=True)

    def _clear_stale_lock(self) -> bool:
        try:
            first = self._path.stat()
        except FileNotFoundError:
            return True
        modified_at = datetime.fromtimestamp(first.st_mtime, tz=timezone.utc)
        if datetime.now(timezone.utc) - modified_at <= self._ttl:
            return False
        try:
            second = self._path.stat()
        except FileNotFoundError:
            return True
        first_signature = (first.st_ino, first.st_mtime_ns, first.st_size)
        second_signature = (second.st_ino, second.st_mtime_ns, second.st_size)
        if first_signature != second_signature:
            return False
        try:
            self._path.unlink()
        except FileNotFoundError:
            pass
        return True

    def _read_payload(self) -> dict[str, object]:
        try:
            payload = json.loads(self._path.read_text(encoding="utf-8"))
        except Exception:
            return {}
        return dict(payload) if isinstance(payload, dict) else {}
