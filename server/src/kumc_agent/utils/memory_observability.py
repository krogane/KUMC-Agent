from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path, PurePosixPath
import signal
import time
from typing import Callable


CGROUP_V2_SOURCE = "cgroup_v2"
CGROUP_V1_SOURCE = "cgroup_v1"
PROC_STATUS_SOURCE = "proc_status"
UNAVAILABLE_SOURCE = "unavailable"

_DEFAULT_CGROUP_ROOT = Path("/sys/fs/cgroup")
_DEFAULT_PROC_CGROUP_PATH = Path("/proc/self/cgroup")
_DEFAULT_PROC_STATUS_PATH = Path("/proc/self/status")
_CGROUP_V1_UNLIMITED_THRESHOLD = 1 << 60
_SIGKILL_RETURN_CODES = frozenset({-int(signal.SIGKILL), 128 + int(signal.SIGKILL)})


class MemoryTerminationCause(str, Enum):
    NOT_SIGKILL = "not_sigkill"
    CGROUP_OOM_KILL = "cgroup_oom_kill"
    POSSIBLE_CGROUP_OOM = "possible_cgroup_oom"
    SIGKILL_UNKNOWN = "sigkill_unknown"


@dataclass(frozen=True)
class MemorySnapshot:
    captured_at_seconds: float
    source: str
    source_path: str = ""
    current_bytes: int | None = None
    peak_bytes: int | None = None
    limit_bytes: int | None = None
    limit_is_unlimited: bool | None = None
    events: tuple[tuple[str, int], ...] = ()

    @property
    def available(self) -> bool:
        return self.source != UNAVAILABLE_SOURCE

    def event_count(self, name: str) -> int:
        normalized = str(name or "").strip()
        for key, value in self.events:
            if key == normalized:
                return value
        return 0

    def as_dict(self) -> dict[str, object]:
        return {
            "available": self.available,
            "captured_at_seconds": self.captured_at_seconds,
            "source": self.source,
            "source_path": self.source_path,
            "current_bytes": self.current_bytes,
            "peak_bytes": self.peak_bytes,
            "limit_bytes": self.limit_bytes,
            "limit_is_unlimited": self.limit_is_unlimited,
            "events": dict(self.events),
        }


@dataclass(frozen=True)
class MemorySnapshotDelta:
    source: str
    source_path: str
    elapsed_seconds: float
    snapshots_comparable: bool
    events_comparable: bool
    current_bytes_delta: int | None = None
    peak_bytes_delta: int | None = None
    event_deltas: tuple[tuple[str, int], ...] = ()

    def event_delta(self, name: str) -> int:
        normalized = str(name or "").strip()
        for key, value in self.event_deltas:
            if key == normalized:
                return value
        return 0

    @property
    def oom_delta(self) -> int:
        return self.event_delta("oom")

    @property
    def oom_kill_delta(self) -> int:
        return self.event_delta("oom_kill")

    @property
    def limit_event_delta(self) -> int:
        return max(
            self.event_delta("max"),
            self.event_delta("limit_hit"),
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "source": self.source,
            "source_path": self.source_path,
            "elapsed_seconds": self.elapsed_seconds,
            "snapshots_comparable": self.snapshots_comparable,
            "events_comparable": self.events_comparable,
            "current_bytes_delta": self.current_bytes_delta,
            "peak_bytes_delta": self.peak_bytes_delta,
            "event_deltas": dict(self.event_deltas),
            "oom_delta": self.oom_delta,
            "oom_kill_delta": self.oom_kill_delta,
            "limit_event_delta": self.limit_event_delta,
        }


def capture_memory_snapshot(
    *,
    cgroup_root: Path | str = _DEFAULT_CGROUP_ROOT,
    proc_cgroup_path: Path | str = _DEFAULT_PROC_CGROUP_PATH,
    proc_status_path: Path | str = _DEFAULT_PROC_STATUS_PATH,
    clock: Callable[[], float] = time.monotonic,
) -> MemorySnapshot:
    captured_at = float(clock())
    root = Path(cgroup_root)
    memberships = _read_cgroup_memberships(Path(proc_cgroup_path))

    for directory in _cgroup_v2_candidates(root, memberships.get("v2", "")):
        snapshot = _capture_cgroup_v2(directory, captured_at=captured_at)
        if snapshot is not None:
            return snapshot

    for directory in _cgroup_v1_candidates(root, memberships.get("v1", "")):
        snapshot = _capture_cgroup_v1(directory, captured_at=captured_at)
        if snapshot is not None:
            return snapshot

    proc_snapshot = _capture_proc_status(
        Path(proc_status_path),
        captured_at=captured_at,
    )
    if proc_snapshot is not None:
        return proc_snapshot
    return MemorySnapshot(
        captured_at_seconds=captured_at,
        source=UNAVAILABLE_SOURCE,
    )


def diff_memory_snapshots(
    before: MemorySnapshot,
    after: MemorySnapshot,
) -> MemorySnapshotDelta:
    elapsed_seconds = max(
        0.0,
        float(after.captured_at_seconds) - float(before.captured_at_seconds),
    )
    snapshots_comparable = bool(
        before.available
        and after.available
        and before.source == after.source
        and before.source_path == after.source_path
    )
    if snapshots_comparable:
        current_delta = _optional_difference(
            before.current_bytes,
            after.current_bytes,
        )
        peak_delta = _optional_difference(before.peak_bytes, after.peak_bytes)
    else:
        current_delta = None
        peak_delta = None

    before_events = dict(before.events)
    after_events = dict(after.events)
    is_cgroup = before.source in {CGROUP_V1_SOURCE, CGROUP_V2_SOURCE}
    events_comparable = bool(snapshots_comparable and is_cgroup)
    event_deltas: dict[str, int] = {}
    if events_comparable:
        for key in sorted(set(before_events) | set(after_events)):
            previous = before_events.get(key, 0)
            current = after_events.get(key, 0)
            if current < previous:
                events_comparable = False
                event_deltas = {}
                break
            event_deltas[key] = current - previous

    return MemorySnapshotDelta(
        source=after.source if snapshots_comparable else UNAVAILABLE_SOURCE,
        source_path=after.source_path if snapshots_comparable else "",
        elapsed_seconds=elapsed_seconds,
        snapshots_comparable=snapshots_comparable,
        events_comparable=events_comparable,
        current_bytes_delta=current_delta,
        peak_bytes_delta=peak_delta,
        event_deltas=tuple(sorted(event_deltas.items())),
    )


def classify_memory_termination(
    return_code: int | None,
    delta: MemorySnapshotDelta,
) -> MemoryTerminationCause:
    if return_code not in _SIGKILL_RETURN_CODES:
        return MemoryTerminationCause.NOT_SIGKILL
    if delta.events_comparable and delta.oom_kill_delta > 0:
        return MemoryTerminationCause.CGROUP_OOM_KILL
    if delta.events_comparable and (
        delta.oom_delta > 0 or delta.limit_event_delta > 0
    ):
        return MemoryTerminationCause.POSSIBLE_CGROUP_OOM
    return MemoryTerminationCause.SIGKILL_UNKNOWN


def _capture_cgroup_v2(
    directory: Path,
    *,
    captured_at: float,
) -> MemorySnapshot | None:
    current = _read_non_negative_int(directory / "memory.current")
    peak = _read_non_negative_int(directory / "memory.peak")
    limit, limit_unlimited, limit_read = _read_limit(
        directory / "memory.max",
        v1=False,
    )
    events, events_read = _read_counter_file(directory / "memory.events")
    if current is None and peak is None and not limit_read and not events_read:
        return None
    return MemorySnapshot(
        captured_at_seconds=captured_at,
        source=CGROUP_V2_SOURCE,
        source_path=str(directory),
        current_bytes=current,
        peak_bytes=peak,
        limit_bytes=limit,
        limit_is_unlimited=limit_unlimited if limit_read else None,
        events=tuple(sorted(events.items())),
    )


def _capture_cgroup_v1(
    directory: Path,
    *,
    captured_at: float,
) -> MemorySnapshot | None:
    current = _read_non_negative_int(directory / "memory.usage_in_bytes")
    peak = _read_non_negative_int(directory / "memory.max_usage_in_bytes")
    limit, limit_unlimited, limit_read = _read_limit(
        directory / "memory.limit_in_bytes",
        v1=True,
    )
    events: dict[str, int] = {}
    fail_count = _read_non_negative_int(directory / "memory.failcnt")
    if fail_count is not None:
        events["limit_hit"] = fail_count
    oom_control, oom_control_read = _read_counter_file(directory / "memory.oom_control")
    if "oom_kill" in oom_control:
        events["oom_kill"] = oom_control["oom_kill"]
    if current is None and peak is None and not limit_read and fail_count is None and not oom_control_read:
        return None
    return MemorySnapshot(
        captured_at_seconds=captured_at,
        source=CGROUP_V1_SOURCE,
        source_path=str(directory),
        current_bytes=current,
        peak_bytes=peak,
        limit_bytes=limit,
        limit_is_unlimited=limit_unlimited if limit_read else None,
        events=tuple(sorted(events.items())),
    )


def _capture_proc_status(
    status_path: Path,
    *,
    captured_at: float,
) -> MemorySnapshot | None:
    try:
        content = status_path.read_text(encoding="utf-8")
    except OSError:
        return None
    values: dict[str, int] = {}
    for line in content.splitlines():
        key, separator, raw_value = line.partition(":")
        if not separator or key not in {"VmRSS", "VmHWM"}:
            continue
        parsed = _parse_proc_memory_value(raw_value)
        if parsed is not None:
            values[key] = parsed
    if not values:
        return None
    return MemorySnapshot(
        captured_at_seconds=captured_at,
        source=PROC_STATUS_SOURCE,
        source_path=str(status_path),
        current_bytes=values.get("VmRSS"),
        peak_bytes=values.get("VmHWM"),
    )


def _read_cgroup_memberships(path: Path) -> dict[str, str]:
    try:
        content = path.read_text(encoding="utf-8")
    except OSError:
        return {}
    memberships: dict[str, str] = {}
    for line in content.splitlines():
        hierarchy, separator, remainder = line.partition(":")
        if not separator:
            continue
        controllers, separator, cgroup_path = remainder.partition(":")
        if not separator:
            continue
        if hierarchy == "0" and not controllers:
            memberships["v2"] = cgroup_path
        elif "memory" in {part.strip() for part in controllers.split(",")}:
            memberships["v1"] = cgroup_path
    return memberships


def _cgroup_v2_candidates(root: Path, membership: str) -> tuple[Path, ...]:
    return _unique_paths(
        _join_membership(root, membership),
        root,
    )


def _cgroup_v1_candidates(root: Path, membership: str) -> tuple[Path, ...]:
    memory_root = root / "memory"
    return _unique_paths(
        _join_membership(memory_root, membership),
        _join_membership(root, membership),
        memory_root,
        root,
    )


def _join_membership(root: Path, membership: str) -> Path:
    parts = tuple(
        part
        for part in PurePosixPath(str(membership or "/")).parts
        if part not in {"/", "", ".", ".."}
    )
    return root.joinpath(*parts)


def _unique_paths(*paths: Path) -> tuple[Path, ...]:
    unique: list[Path] = []
    seen: set[str] = set()
    for path in paths:
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        unique.append(path)
    return tuple(unique)


def _read_non_negative_int(path: Path) -> int | None:
    try:
        raw = path.read_text(encoding="utf-8").strip()
        parsed = int(raw)
    except (OSError, ValueError):
        return None
    return parsed if parsed >= 0 else None


def _read_limit(path: Path, *, v1: bool) -> tuple[int | None, bool, bool]:
    try:
        raw = path.read_text(encoding="utf-8").strip()
    except OSError:
        return None, False, False
    if raw.lower() == "max":
        return None, True, True
    try:
        parsed = int(raw)
    except ValueError:
        return None, False, False
    if parsed < 0:
        return None, False, False
    if v1 and parsed >= _CGROUP_V1_UNLIMITED_THRESHOLD:
        return None, True, True
    return parsed, False, True


def _read_counter_file(path: Path) -> tuple[dict[str, int], bool]:
    try:
        content = path.read_text(encoding="utf-8")
    except OSError:
        return {}, False
    counters: dict[str, int] = {}
    for line in content.splitlines():
        parts = line.split()
        if len(parts) != 2:
            continue
        key, raw_value = parts
        try:
            value = int(raw_value)
        except ValueError:
            continue
        if value >= 0:
            counters[key] = value
    return counters, True


def _parse_proc_memory_value(raw: str) -> int | None:
    parts = str(raw or "").split()
    if not parts:
        return None
    try:
        value = int(parts[0])
    except ValueError:
        return None
    if value < 0:
        return None
    if len(parts) == 1:
        return value
    if parts[1].lower() == "kb":
        return value * 1024
    return None


def _optional_difference(before: int | None, after: int | None) -> int | None:
    if before is None or after is None:
        return None
    return after - before
