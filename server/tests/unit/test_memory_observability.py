from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from kumc_agent.utils.memory_observability import (
    CGROUP_V1_SOURCE,
    CGROUP_V2_SOURCE,
    PROC_STATUS_SOURCE,
    UNAVAILABLE_SOURCE,
    MemorySnapshot,
    MemoryTerminationCause,
    capture_memory_snapshot,
    classify_memory_termination,
    diff_memory_snapshots,
)


def _snapshot(
    *,
    captured_at: float,
    source: str = CGROUP_V2_SOURCE,
    source_path: str = "/sys/fs/cgroup/example",
    current: int = 100,
    peak: int = 200,
    events: dict[str, int] | None = None,
) -> MemorySnapshot:
    return MemorySnapshot(
        captured_at_seconds=captured_at,
        source=source,
        source_path=source_path,
        current_bytes=current,
        peak_bytes=peak,
        limit_bytes=1_000,
        limit_is_unlimited=False,
        events=tuple(sorted((events or {}).items())),
    )


class MemoryObservabilityTests(unittest.TestCase):
    def test_reads_nested_cgroup_v2_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            cgroup_root = base / "cgroup"
            cgroup_dir = cgroup_root / "system.slice" / "kumc.service"
            cgroup_dir.mkdir(parents=True)
            (cgroup_dir / "memory.current").write_text("1048576\n", encoding="utf-8")
            (cgroup_dir / "memory.peak").write_text("2097152\n", encoding="utf-8")
            (cgroup_dir / "memory.max").write_text("max\n", encoding="utf-8")
            (cgroup_dir / "memory.events").write_text(
                "low 0\nhigh 2\nmax 3\noom 1\noom_kill 1\n",
                encoding="utf-8",
            )
            proc_cgroup = base / "self.cgroup"
            proc_cgroup.write_text(
                "0::/system.slice/kumc.service\n",
                encoding="utf-8",
            )

            snapshot = capture_memory_snapshot(
                cgroup_root=cgroup_root,
                proc_cgroup_path=proc_cgroup,
                proc_status_path=base / "missing-status",
                clock=lambda: 12.5,
            )

            self.assertEqual(snapshot.source, CGROUP_V2_SOURCE)
            self.assertEqual(snapshot.source_path, str(cgroup_dir))
            self.assertEqual(snapshot.current_bytes, 1_048_576)
            self.assertEqual(snapshot.peak_bytes, 2_097_152)
            self.assertIsNone(snapshot.limit_bytes)
            self.assertTrue(snapshot.limit_is_unlimited)
            self.assertEqual(snapshot.event_count("oom_kill"), 1)
            self.assertEqual(snapshot.captured_at_seconds, 12.5)

    def test_reads_cgroup_v1_snapshot_and_normalizes_unlimited_limit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            cgroup_root = base / "cgroup"
            cgroup_dir = cgroup_root / "memory" / "docker" / "abc"
            cgroup_dir.mkdir(parents=True)
            (cgroup_dir / "memory.usage_in_bytes").write_text("512\n", encoding="utf-8")
            (cgroup_dir / "memory.max_usage_in_bytes").write_text("1024\n", encoding="utf-8")
            (cgroup_dir / "memory.limit_in_bytes").write_text(
                str(1 << 62),
                encoding="utf-8",
            )
            (cgroup_dir / "memory.failcnt").write_text("4\n", encoding="utf-8")
            (cgroup_dir / "memory.oom_control").write_text(
                "oom_kill_disable 0\nunder_oom 0\noom_kill 2\n",
                encoding="utf-8",
            )
            proc_cgroup = base / "self.cgroup"
            proc_cgroup.write_text("5:cpu,memory:/docker/abc\n", encoding="utf-8")

            snapshot = capture_memory_snapshot(
                cgroup_root=cgroup_root,
                proc_cgroup_path=proc_cgroup,
                proc_status_path=base / "missing-status",
                clock=lambda: 5.0,
            )

            self.assertEqual(snapshot.source, CGROUP_V1_SOURCE)
            self.assertEqual(snapshot.source_path, str(cgroup_dir))
            self.assertEqual(snapshot.current_bytes, 512)
            self.assertEqual(snapshot.peak_bytes, 1024)
            self.assertIsNone(snapshot.limit_bytes)
            self.assertTrue(snapshot.limit_is_unlimited)
            self.assertEqual(snapshot.event_count("limit_hit"), 4)
            self.assertEqual(snapshot.event_count("oom_kill"), 2)

    def test_falls_back_to_proc_status(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            status = base / "status"
            status.write_text(
                "Name:\tpython\nVmHWM:\t2048 kB\nVmRSS:\t1024 kB\n",
                encoding="utf-8",
            )

            snapshot = capture_memory_snapshot(
                cgroup_root=base / "missing-cgroup",
                proc_cgroup_path=base / "missing-self-cgroup",
                proc_status_path=status,
                clock=lambda: 1.0,
            )

            self.assertEqual(snapshot.source, PROC_STATUS_SOURCE)
            self.assertEqual(snapshot.current_bytes, 1024 * 1024)
            self.assertEqual(snapshot.peak_bytes, 2048 * 1024)
            self.assertIsNone(snapshot.limit_bytes)
            self.assertIsNone(snapshot.limit_is_unlimited)
            self.assertFalse(diff_memory_snapshots(snapshot, snapshot).events_comparable)

    def test_returns_unavailable_when_all_sources_are_missing_or_invalid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            status = base / "status"
            status.write_text("VmRSS:\tnot-a-number kB\n", encoding="utf-8")

            snapshot = capture_memory_snapshot(
                cgroup_root=base / "missing-cgroup",
                proc_cgroup_path=base / "missing-self-cgroup",
                proc_status_path=status,
                clock=lambda: 3.0,
            )

            self.assertEqual(snapshot.source, UNAVAILABLE_SOURCE)
            self.assertFalse(snapshot.available)
            self.assertEqual(snapshot.as_dict()["events"], {})

    def test_delta_and_oom_kill_classification(self) -> None:
        before = _snapshot(
            captured_at=10.0,
            current=100,
            peak=200,
            events={"max": 1, "oom": 2, "oom_kill": 3},
        )
        after = _snapshot(
            captured_at=12.5,
            current=160,
            peak=260,
            events={"max": 2, "oom": 3, "oom_kill": 4},
        )

        delta = diff_memory_snapshots(before, after)

        self.assertTrue(delta.snapshots_comparable)
        self.assertTrue(delta.events_comparable)
        self.assertEqual(delta.elapsed_seconds, 2.5)
        self.assertEqual(delta.current_bytes_delta, 60)
        self.assertEqual(delta.peak_bytes_delta, 60)
        self.assertEqual(delta.oom_delta, 1)
        self.assertEqual(delta.oom_kill_delta, 1)
        self.assertEqual(delta.limit_event_delta, 1)
        self.assertEqual(
            classify_memory_termination(137, delta),
            MemoryTerminationCause.CGROUP_OOM_KILL,
        )
        self.assertEqual(
            classify_memory_termination(-9, delta),
            MemoryTerminationCause.CGROUP_OOM_KILL,
        )

    def test_sigkill_with_limit_event_is_only_possible_oom(self) -> None:
        before = _snapshot(captured_at=1.0, events={"max": 2, "oom": 0})
        after = _snapshot(captured_at=2.0, events={"max": 3, "oom": 0})

        delta = diff_memory_snapshots(before, after)

        self.assertEqual(
            classify_memory_termination(137, delta),
            MemoryTerminationCause.POSSIBLE_CGROUP_OOM,
        )

    def test_sigkill_without_oom_evidence_is_unknown(self) -> None:
        before = _snapshot(captured_at=1.0, events={"oom": 0, "oom_kill": 0})
        after = _snapshot(captured_at=2.0, events={"oom": 0, "oom_kill": 0})

        delta = diff_memory_snapshots(before, after)

        self.assertEqual(
            classify_memory_termination(137, delta),
            MemoryTerminationCause.SIGKILL_UNKNOWN,
        )
        self.assertEqual(
            classify_memory_termination(1, delta),
            MemoryTerminationCause.NOT_SIGKILL,
        )

    def test_event_counter_reset_is_not_treated_as_oom_evidence(self) -> None:
        before = _snapshot(captured_at=1.0, events={"oom_kill": 5})
        after = _snapshot(captured_at=2.0, events={"oom_kill": 1})

        delta = diff_memory_snapshots(before, after)

        self.assertTrue(delta.snapshots_comparable)
        self.assertFalse(delta.events_comparable)
        self.assertEqual(delta.event_deltas, ())
        self.assertEqual(
            classify_memory_termination(137, delta),
            MemoryTerminationCause.SIGKILL_UNKNOWN,
        )

    def test_different_cgroup_paths_are_not_comparable(self) -> None:
        before = _snapshot(
            captured_at=1.0,
            source_path="/sys/fs/cgroup/old",
            events={"oom_kill": 0},
        )
        after = _snapshot(
            captured_at=2.0,
            source_path="/sys/fs/cgroup/new",
            events={"oom_kill": 1},
        )

        delta = diff_memory_snapshots(before, after)

        self.assertFalse(delta.snapshots_comparable)
        self.assertFalse(delta.events_comparable)
        self.assertIsNone(delta.current_bytes_delta)
        self.assertEqual(delta.source, UNAVAILABLE_SOURCE)


if __name__ == "__main__":
    unittest.main()
