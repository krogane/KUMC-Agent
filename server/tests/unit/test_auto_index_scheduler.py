from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from kumc_agent.features.scheduling.auto_index import (
    AutoIndexExecutionResult,
    AutoIndexSchedule,
    AutoIndexScheduler,
    AutoIndexSchedulerStateError,
    FileAutoIndexSchedulerStateStore,
)

JST = ZoneInfo("Asia/Tokyo")


class _MutableClock:
    def __init__(self, value: datetime) -> None:
        self.value = value

    def __call__(self) -> datetime:
        return self.value

    def advance(self, **kwargs: float) -> None:
        self.value += timedelta(**kwargs)


def _schedule() -> AutoIndexSchedule:
    return AutoIndexSchedule(
        enabled=True,
        scheduled_time="06:00",
        weekdays=(0, 1, 2, 3, 4),
        catch_up_window_minutes=360,
        retry_initial_delay_seconds=60,
        retry_max_delay_seconds=900,
        retry_backoff_multiplier=2.0,
    )


def _slot_record(state: dict[str, object]) -> dict[str, object]:
    slots = state["slots"]
    if not isinstance(slots, dict) or len(slots) != 1:
        raise AssertionError(f"Expected one scheduler slot, got: {slots!r}")
    record = next(iter(slots.values()))
    if not isinstance(record, dict):
        raise AssertionError(f"Invalid scheduler slot: {record!r}")
    return record


class AutoIndexSchedulerTests(unittest.IsolatedAsyncioTestCase):
    async def test_retry_delay_uses_capped_exponential_backoff(self) -> None:
        schedule = _schedule()
        self.assertEqual(schedule.retry_delay(attempt_count=1), timedelta(seconds=60))
        self.assertEqual(schedule.retry_delay(attempt_count=2), timedelta(seconds=120))
        self.assertEqual(schedule.retry_delay(attempt_count=10), timedelta(seconds=900))

    async def test_catch_up_runs_after_exact_minute_and_expires_after_window(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            calls = 0

            async def execute() -> AutoIndexExecutionResult:
                nonlocal calls
                calls += 1
                return AutoIndexExecutionResult.success()

            clock = _MutableClock(datetime(2026, 8, 3, 9, 0, tzinfo=JST))
            scheduler = AutoIndexScheduler(
                schedule=_schedule(),
                state_store=FileAutoIndexSchedulerStateStore(
                    Path(tmp) / "catch-up.json"
                ),
                execute=execute,
                now=clock,
            )
            self.assertEqual(await scheduler.tick(), "succeeded")
            self.assertEqual(calls, 1)

            expired_calls = 0

            async def execute_expired() -> AutoIndexExecutionResult:
                nonlocal expired_calls
                expired_calls += 1
                return AutoIndexExecutionResult.success()

            expired_scheduler = AutoIndexScheduler(
                schedule=_schedule(),
                state_store=FileAutoIndexSchedulerStateStore(
                    Path(tmp) / "expired.json"
                ),
                execute=execute_expired,
                now=lambda: datetime(2026, 8, 3, 12, 1, tzinfo=JST),
            )
            self.assertEqual(await expired_scheduler.tick(), "idle")
            self.assertEqual(expired_calls, 0)

    async def test_busy_result_retries_with_backoff_and_records_success(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            clock = _MutableClock(datetime(2026, 8, 3, 6, 0, tzinfo=JST))
            outcomes = [
                AutoIndexExecutionResult.retry("indexing_busy"),
                AutoIndexExecutionResult.success(),
            ]

            async def execute() -> AutoIndexExecutionResult:
                return outcomes.pop(0)

            store = FileAutoIndexSchedulerStateStore(Path(tmp) / "state.json")
            scheduler = AutoIndexScheduler(
                schedule=_schedule(),
                state_store=store,
                execute=execute,
                now=clock,
            )

            self.assertEqual(await scheduler.tick(), "retry_wait")
            record = _slot_record(store.read())
            self.assertEqual(record["attempt_count"], 1)
            self.assertEqual(record["last_error"], "indexing_busy")
            self.assertIsNotNone(record["next_retry_at"])
            self.assertIsNone(store.read()["last_success_at"])

            self.assertEqual(await scheduler.tick(), "idle")
            self.assertEqual(len(outcomes), 1)
            clock.advance(seconds=60)
            self.assertEqual(await scheduler.tick(), "succeeded")
            record = _slot_record(store.read())
            self.assertEqual(record["attempt_count"], 2)
            self.assertEqual(record["status"], "succeeded")
            self.assertIsNotNone(store.read()["last_success_at"])

    async def test_restart_does_not_repeat_succeeded_slot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            clock = _MutableClock(datetime(2026, 8, 3, 6, 5, tzinfo=JST))
            calls = 0

            async def execute() -> AutoIndexExecutionResult:
                nonlocal calls
                calls += 1
                return AutoIndexExecutionResult.success()

            store_path = Path(tmp) / "state.json"
            first = AutoIndexScheduler(
                schedule=_schedule(),
                state_store=FileAutoIndexSchedulerStateStore(store_path),
                execute=execute,
                now=clock,
                owner_id="first-process",
            )
            self.assertEqual(await first.tick(), "succeeded")

            restarted = AutoIndexScheduler(
                schedule=_schedule(),
                state_store=FileAutoIndexSchedulerStateStore(store_path),
                execute=execute,
                now=clock,
                owner_id="restarted-process",
            )
            self.assertEqual(await restarted.tick(), "idle")
            self.assertEqual(calls, 1)

            clock.advance(days=1)
            self.assertEqual(await restarted.tick(), "succeeded")
            self.assertEqual(calls, 2)
            slots = restarted.state_store.read()["slots"]
            self.assertIsInstance(slots, dict)
            self.assertEqual(len(slots), 2)

    async def test_two_schedulers_share_one_durable_claim(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            clock = _MutableClock(datetime(2026, 8, 3, 6, 0, tzinfo=JST))
            started = asyncio.Event()
            release = asyncio.Event()
            calls = 0

            async def execute() -> AutoIndexExecutionResult:
                nonlocal calls
                calls += 1
                started.set()
                await release.wait()
                return AutoIndexExecutionResult.success()

            store_path = Path(tmp) / "state.json"
            first = AutoIndexScheduler(
                schedule=_schedule(),
                state_store=FileAutoIndexSchedulerStateStore(store_path),
                execute=execute,
                now=clock,
                owner_id="process-a",
                claim_heartbeat_seconds=0.1,
            )
            second = AutoIndexScheduler(
                schedule=_schedule(),
                state_store=FileAutoIndexSchedulerStateStore(store_path),
                execute=execute,
                now=clock,
                owner_id="process-b",
                claim_heartbeat_seconds=0.1,
            )

            first_task = asyncio.create_task(first.tick())
            await started.wait()
            self.assertEqual(await second.tick(), "idle")
            self.assertEqual(calls, 1)
            release.set()
            self.assertEqual(await first_task, "succeeded")

    async def test_expired_claim_is_recovered_after_process_restart(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            clock = _MutableClock(datetime(2026, 8, 3, 6, 0, tzinfo=JST))
            store = FileAutoIndexSchedulerStateStore(Path(tmp) / "state.json")
            slot = _schedule().due_slot(clock())
            self.assertIsNotNone(slot)
            claim = store.claim(
                slot=slot,
                now=clock(),
                owner_id="crashed-process",
                lease_seconds=30,
            )
            self.assertIsNotNone(claim)

            clock.advance(seconds=31)

            async def execute() -> AutoIndexExecutionResult:
                return AutoIndexExecutionResult.success()

            restarted = AutoIndexScheduler(
                schedule=_schedule(),
                state_store=store,
                execute=execute,
                now=clock,
                owner_id="replacement-process",
            )
            self.assertEqual(await restarted.tick(), "succeeded")
            self.assertEqual(_slot_record(store.read())["attempt_count"], 2)

    async def test_retry_state_becomes_exhausted_after_catch_up_window(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            clock = _MutableClock(datetime(2026, 8, 3, 11, 59, tzinfo=JST))

            async def execute() -> AutoIndexExecutionResult:
                return AutoIndexExecutionResult.retry("indexing_busy")

            store = FileAutoIndexSchedulerStateStore(Path(tmp) / "state.json")
            scheduler = AutoIndexScheduler(
                schedule=_schedule(),
                state_store=store,
                execute=execute,
                now=clock,
            )
            self.assertEqual(await scheduler.tick(), "retry_wait")
            clock.advance(minutes=2)
            self.assertEqual(await scheduler.tick(), "idle")
            record = _slot_record(store.read())
            self.assertEqual(record["status"], "exhausted")
            self.assertEqual(record["last_error"], "catch_up_window_exhausted")

    async def test_corrupt_state_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.json"
            path.write_text("{not-json", encoding="utf-8")
            store = FileAutoIndexSchedulerStateStore(path)
            with self.assertRaises(AutoIndexSchedulerStateError):
                store.validate()

            async def execute() -> AutoIndexExecutionResult:
                return AutoIndexExecutionResult.success()

            scheduler = AutoIndexScheduler(
                schedule=_schedule(),
                state_store=store,
                execute=execute,
                now=lambda: datetime(2026, 8, 3, 6, 0, tzinfo=JST),
            )
            with self.assertRaises(AutoIndexSchedulerStateError):
                await scheduler.tick()


class AutoIndexSchedulerProcessTests(unittest.TestCase):
    def test_two_processes_cannot_claim_the_same_slot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "state.json"
            start_path = Path(tmp) / "start"
            script = """
from datetime import datetime
from pathlib import Path
import sys
import time
from zoneinfo import ZoneInfo
from kumc_agent.features.scheduling.auto_index import (
    AutoIndexSchedule,
    FileAutoIndexSchedulerStateStore,
)

state_path = Path(sys.argv[1])
start_path = Path(sys.argv[2])
owner = sys.argv[3]
while not start_path.exists():
    time.sleep(0.001)
schedule = AutoIndexSchedule(
    enabled=True,
    scheduled_time='06:00',
    weekdays=(0, 1, 2, 3, 4),
)
now = datetime(2026, 8, 3, 6, 0, tzinfo=ZoneInfo('Asia/Tokyo'))
claim = FileAutoIndexSchedulerStateStore(state_path).claim(
    slot=schedule.due_slot(now),
    now=now,
    owner_id=owner,
    lease_seconds=120,
)
print('claimed' if claim is not None else 'idle')
"""
            environment = dict(os.environ)
            environment["PYTHONPATH"] = str(SRC)
            processes = [
                subprocess.Popen(
                    [
                        sys.executable,
                        "-c",
                        script,
                        str(state_path),
                        str(start_path),
                        owner,
                    ],
                    env=environment,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                for owner in ("process-a", "process-b")
            ]
            start_path.write_text("go", encoding="utf-8")
            outputs: list[str] = []
            for process in processes:
                stdout, stderr = process.communicate(timeout=5)
                self.assertEqual(process.returncode, 0, stderr)
                outputs.append(stdout.strip())
            self.assertEqual(sorted(outputs), ["claimed", "idle"])


if __name__ == "__main__":
    unittest.main()
