from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import datetime, time, timedelta, timezone
import fcntl
import json
import logging
import math
import os
from pathlib import Path
import re
import tempfile
import uuid
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

logger = logging.getLogger(__name__)

_STATE_VERSION = 1
_MAX_RETAINED_SLOTS = 64
_DEFAULT_TIMEZONE = "Asia/Tokyo"
_DEFAULT_POLL_INTERVAL_SECONDS = 20.0
_CLAIM_LEASE_SECONDS = 120.0
_CLAIM_HEARTBEAT_SECONDS = 30.0
_TERMINAL_STATUSES = frozenset({"succeeded", "exhausted"})
_ACTIVE_STATUSES = frozenset({"running", "retry_wait"})
_ERROR_CODE_PATTERN = re.compile(r"[^A-Za-z0-9_.:-]+")


class AutoIndexSchedulerStateError(RuntimeError):
    """The durable scheduler state cannot be trusted or updated safely."""


class AutoIndexSchedulerClaimLostError(AutoIndexSchedulerStateError):
    """Another scheduler process replaced or completed the current claim."""


@dataclass(frozen=True)
class AutoIndexExecutionResult:
    succeeded: bool
    retryable: bool = True
    error_code: str = ""

    @classmethod
    def success(cls) -> AutoIndexExecutionResult:
        return cls(succeeded=True, retryable=False)

    @classmethod
    def retry(cls, error_code: str) -> AutoIndexExecutionResult:
        return cls(
            succeeded=False,
            retryable=True,
            error_code=_sanitize_error_code(error_code),
        )

    @classmethod
    def failure(cls, error_code: str) -> AutoIndexExecutionResult:
        return cls(
            succeeded=False,
            retryable=False,
            error_code=_sanitize_error_code(error_code),
        )


@dataclass(frozen=True)
class ScheduledSlot:
    idempotency_key: str
    scheduled_for: datetime
    deadline: datetime


@dataclass(frozen=True)
class SchedulerClaim:
    idempotency_key: str
    owner_id: str
    attempt_count: int
    scheduled_for: datetime
    deadline: datetime


@dataclass(frozen=True)
class AutoIndexSchedule:
    enabled: bool
    scheduled_time: str
    weekdays: tuple[int, ...]
    catch_up_window_minutes: int = 360
    retry_initial_delay_seconds: float = 60.0
    retry_max_delay_seconds: float = 900.0
    retry_backoff_multiplier: float = 2.0
    timezone_name: str = _DEFAULT_TIMEZONE
    poll_interval_seconds: float = _DEFAULT_POLL_INTERVAL_SECONDS

    def __post_init__(self) -> None:
        _parse_hhmm(self.scheduled_time)
        invalid_weekdays = [value for value in self.weekdays if value < 0 or value > 6]
        if invalid_weekdays:
            raise ValueError(f"Invalid scheduler weekdays: {invalid_weekdays}")
        if self.catch_up_window_minutes <= 0:
            raise ValueError("auto_index_catch_up_window_minutes must be positive")
        if self.retry_initial_delay_seconds <= 0:
            raise ValueError("auto_index_retry_initial_delay_seconds must be positive")
        if self.retry_max_delay_seconds < self.retry_initial_delay_seconds:
            raise ValueError(
                "auto_index_retry_max_delay_seconds must be greater than or equal "
                "to auto_index_retry_initial_delay_seconds"
            )
        if self.retry_backoff_multiplier < 1.0:
            raise ValueError("auto_index_retry_backoff_multiplier must be at least 1.0")
        if self.poll_interval_seconds <= 0:
            raise ValueError("scheduler poll interval must be positive")
        try:
            ZoneInfo(self.timezone_name)
        except ZoneInfoNotFoundError as exc:
            raise ValueError(f"Unknown scheduler timezone: {self.timezone_name}") from exc

    @classmethod
    def from_config(cls, config: object) -> AutoIndexSchedule:
        initial_delay = max(
            1.0,
            float(getattr(config, "auto_index_retry_initial_delay_seconds", 60.0)),
        )
        return cls(
            enabled=bool(getattr(config, "auto_index_enabled", False)),
            scheduled_time=str(getattr(config, "auto_index_time", "06:00")),
            weekdays=tuple(
                dict.fromkeys(
                    int(value)
                    for value in getattr(config, "auto_index_weekdays", [])
                )
            ),
            catch_up_window_minutes=max(
                1,
                int(getattr(config, "auto_index_catch_up_window_minutes", 360)),
            ),
            retry_initial_delay_seconds=initial_delay,
            retry_max_delay_seconds=max(
                initial_delay,
                float(getattr(config, "auto_index_retry_max_delay_seconds", 900.0)),
            ),
            retry_backoff_multiplier=max(
                1.0,
                float(getattr(config, "auto_index_retry_backoff_multiplier", 2.0)),
            ),
        )

    @property
    def timezone(self) -> ZoneInfo:
        return ZoneInfo(self.timezone_name)

    def due_slot(self, now: datetime) -> ScheduledSlot | None:
        normalized_now = _require_aware(now).astimezone(self.timezone)
        hour, minute = _parse_hhmm(self.scheduled_time)
        window = timedelta(minutes=self.catch_up_window_minutes)
        days_to_check = max(2, math.ceil(self.catch_up_window_minutes / 1440) + 1)
        for days_back in range(days_to_check):
            slot_date = normalized_now.date() - timedelta(days=days_back)
            if self.weekdays and slot_date.weekday() not in set(self.weekdays):
                continue
            scheduled_local = datetime.combine(
                slot_date,
                time(hour=hour, minute=minute),
                tzinfo=self.timezone,
            )
            if scheduled_local > normalized_now:
                continue
            deadline_local = scheduled_local + window
            if normalized_now > deadline_local:
                continue
            scheduled_for = scheduled_local.astimezone(timezone.utc)
            deadline = deadline_local.astimezone(timezone.utc)
            slot_label = scheduled_local.strftime("%Y-%m-%dT%H:%M")
            timezone_label = self.timezone_name.replace("/", "-")
            return ScheduledSlot(
                idempotency_key=f"auto-index:{slot_label}:{timezone_label}",
                scheduled_for=scheduled_for,
                deadline=deadline,
            )
        return None

    def retry_delay(self, *, attempt_count: int) -> timedelta:
        exponent = max(0, int(attempt_count) - 1)
        delay = self.retry_initial_delay_seconds * (
            self.retry_backoff_multiplier**exponent
        )
        return timedelta(seconds=min(delay, self.retry_max_delay_seconds))


class FileAutoIndexSchedulerStateStore:
    """Atomic, cross-process scheduler state guarded by ``flock``."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.lock_path = self.path.with_name(f"{self.path.name}.lock")

    def validate(self) -> None:
        with self._exclusive_lock():
            self._read_unlocked()

    def read(self) -> dict[str, object]:
        with self._exclusive_lock():
            payload = self._read_unlocked()
        return json.loads(json.dumps(payload))

    def claim(
        self,
        *,
        slot: ScheduledSlot | None,
        now: datetime,
        owner_id: str,
        lease_seconds: float,
    ) -> SchedulerClaim | None:
        normalized_now = _require_aware(now).astimezone(timezone.utc)
        with self._exclusive_lock():
            state = self._read_unlocked()
            changed = self._expire_slots_unlocked(state, now=normalized_now)
            if slot is None:
                if changed:
                    self._write_unlocked(state)
                return None

            slots = _state_slots(state)
            raw_record = slots.get(slot.idempotency_key)
            if raw_record is not None and not isinstance(raw_record, dict):
                raise AutoIndexSchedulerStateError(
                    f"Invalid scheduler slot state: {slot.idempotency_key}"
                )
            record: dict[str, object] = dict(raw_record or {})
            status = str(record.get("status") or "")
            if status in _TERMINAL_STATUSES:
                if changed:
                    self._write_unlocked(state)
                return None
            if status == "running":
                claim_expires_at = _parse_optional_datetime(
                    record.get("claim_expires_at"),
                    field="claim_expires_at",
                )
                if claim_expires_at is None:
                    raise AutoIndexSchedulerStateError(
                        "Running scheduler slot has no claim expiry"
                    )
                if claim_expires_at > normalized_now:
                    if changed:
                        self._write_unlocked(state)
                    return None
                record["last_failure_at"] = _format_datetime(normalized_now)
                record["last_error"] = "scheduler_claim_expired"
                state["last_failure_at"] = _format_datetime(normalized_now)
            elif status == "retry_wait":
                next_retry_at = _parse_optional_datetime(
                    record.get("next_retry_at"),
                    field="next_retry_at",
                )
                if next_retry_at is None:
                    raise AutoIndexSchedulerStateError(
                        "Retrying scheduler slot has no next retry time"
                    )
                if next_retry_at > normalized_now:
                    if changed:
                        self._write_unlocked(state)
                    return None
            elif status:
                raise AutoIndexSchedulerStateError(
                    f"Unknown scheduler slot status: {status}"
                )

            attempt_count = _parse_attempt_count(record.get("attempt_count")) + 1
            claim_expires_at = normalized_now + timedelta(seconds=max(1.0, lease_seconds))
            record.update(
                {
                    "idempotency_key": slot.idempotency_key,
                    "scheduled_for": _format_datetime(slot.scheduled_for),
                    "deadline_at": _format_datetime(slot.deadline),
                    "status": "running",
                    "attempt_count": attempt_count,
                    "last_attempt_at": _format_datetime(normalized_now),
                    "claim_owner": owner_id,
                    "claim_expires_at": _format_datetime(claim_expires_at),
                    "next_retry_at": None,
                }
            )
            slots[slot.idempotency_key] = record
            state["last_attempt_at"] = _format_datetime(normalized_now)
            self._prune_slots_unlocked(state)
            self._write_unlocked(state)
            return SchedulerClaim(
                idempotency_key=slot.idempotency_key,
                owner_id=owner_id,
                attempt_count=attempt_count,
                scheduled_for=slot.scheduled_for,
                deadline=slot.deadline,
            )

    def renew_claim(
        self,
        claim: SchedulerClaim,
        *,
        now: datetime,
        lease_seconds: float,
    ) -> None:
        normalized_now = _require_aware(now).astimezone(timezone.utc)
        with self._exclusive_lock():
            state = self._read_unlocked()
            record = self._owned_running_record(state, claim)
            record["claim_expires_at"] = _format_datetime(
                normalized_now + timedelta(seconds=max(1.0, lease_seconds))
            )
            self._write_unlocked(state)

    def mark_succeeded(self, claim: SchedulerClaim, *, now: datetime) -> None:
        normalized_now = _require_aware(now).astimezone(timezone.utc)
        with self._exclusive_lock():
            state = self._read_unlocked()
            record = self._owned_running_record(state, claim)
            record.update(
                {
                    "status": "succeeded",
                    "completed_at": _format_datetime(normalized_now),
                    "last_success_at": _format_datetime(normalized_now),
                    "last_error": "",
                    "next_retry_at": None,
                    "claim_owner": None,
                    "claim_expires_at": None,
                }
            )
            state["last_success_at"] = _format_datetime(normalized_now)
            self._prune_slots_unlocked(state)
            self._write_unlocked(state)

    def mark_failed(
        self,
        claim: SchedulerClaim,
        *,
        now: datetime,
        error_code: str,
        retryable: bool,
        retry_delay: timedelta,
    ) -> str:
        normalized_now = _require_aware(now).astimezone(timezone.utc)
        with self._exclusive_lock():
            state = self._read_unlocked()
            record = self._owned_running_record(state, claim)
            next_retry_at = normalized_now + retry_delay
            should_retry = bool(retryable and next_retry_at <= claim.deadline)
            status = "retry_wait" if should_retry else "exhausted"
            record.update(
                {
                    "status": status,
                    "last_failure_at": _format_datetime(normalized_now),
                    "last_error": _sanitize_error_code(error_code),
                    "next_retry_at": (
                        _format_datetime(next_retry_at) if should_retry else None
                    ),
                    "completed_at": (
                        None if should_retry else _format_datetime(normalized_now)
                    ),
                    "claim_owner": None,
                    "claim_expires_at": None,
                }
            )
            state["last_failure_at"] = _format_datetime(normalized_now)
            self._prune_slots_unlocked(state)
            self._write_unlocked(state)
            return status

    def _owned_running_record(
        self,
        state: dict[str, object],
        claim: SchedulerClaim,
    ) -> dict[str, object]:
        record = _state_slots(state).get(claim.idempotency_key)
        if not isinstance(record, dict):
            raise AutoIndexSchedulerClaimLostError(
                f"Scheduler claim is missing: {claim.idempotency_key}"
            )
        if (
            str(record.get("status") or "") != "running"
            or str(record.get("claim_owner") or "") != claim.owner_id
        ):
            raise AutoIndexSchedulerClaimLostError(
                f"Scheduler claim owner changed: {claim.idempotency_key}"
            )
        return record

    def _expire_slots_unlocked(
        self,
        state: dict[str, object],
        *,
        now: datetime,
    ) -> bool:
        changed = False
        for record in _state_slots(state).values():
            if not isinstance(record, dict):
                raise AutoIndexSchedulerStateError("Invalid scheduler slot record")
            if str(record.get("status") or "") not in _ACTIVE_STATUSES:
                continue
            deadline = _parse_optional_datetime(
                record.get("deadline_at"),
                field="deadline_at",
            )
            if deadline is None:
                raise AutoIndexSchedulerStateError(
                    "Active scheduler slot has no catch-up deadline"
                )
            if deadline >= now:
                continue
            record.update(
                {
                    "status": "exhausted",
                    "completed_at": _format_datetime(now),
                    "last_failure_at": _format_datetime(now),
                    "last_error": "catch_up_window_exhausted",
                    "next_retry_at": None,
                    "claim_owner": None,
                    "claim_expires_at": None,
                }
            )
            state["last_failure_at"] = _format_datetime(now)
            changed = True
        return changed

    def _read_unlocked(self) -> dict[str, object]:
        if not self.path.exists():
            return {
                "version": _STATE_VERSION,
                "last_attempt_at": None,
                "last_success_at": None,
                "last_failure_at": None,
                "slots": {},
            }
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise AutoIndexSchedulerStateError(
                f"Unable to read scheduler state: {self.path}"
            ) from exc
        if not isinstance(payload, dict):
            raise AutoIndexSchedulerStateError("Scheduler state root must be an object")
        try:
            version = int(payload.get("version") or 0)
        except (TypeError, ValueError) as exc:
            raise AutoIndexSchedulerStateError(
                "Invalid scheduler state version"
            ) from exc
        if version != _STATE_VERSION:
            raise AutoIndexSchedulerStateError("Unsupported scheduler state version")
        if not isinstance(payload.get("slots"), dict):
            raise AutoIndexSchedulerStateError("Scheduler state slots must be an object")
        return payload

    def _write_unlocked(self, state: dict[str, object]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{self.path.name}.",
            suffix=".tmp",
            dir=self.path.parent,
        )
        temporary_path = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                json.dump(
                    state,
                    handle,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_path, self.path)
            _fsync_directory(self.path.parent)
        except BaseException:
            temporary_path.unlink(missing_ok=True)
            raise

    def _prune_slots_unlocked(self, state: dict[str, object]) -> None:
        slots = _state_slots(state)
        if len(slots) <= _MAX_RETAINED_SLOTS:
            return
        ordered = sorted(
            slots.items(),
            key=lambda item: str(
                item[1].get("scheduled_for") if isinstance(item[1], dict) else ""
            ),
            reverse=True,
        )
        state["slots"] = dict(ordered[:_MAX_RETAINED_SLOTS])

    @contextmanager
    def _exclusive_lock(self) -> Iterator[None]:
        try:
            self.lock_path.parent.mkdir(parents=True, exist_ok=True)
            with self.lock_path.open("a+", encoding="utf-8") as handle:
                try:
                    os.chmod(self.lock_path, 0o600)
                except OSError:
                    pass
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        except AutoIndexSchedulerStateError:
            raise
        except OSError as exc:
            raise AutoIndexSchedulerStateError(
                f"Unable to lock scheduler state: {self.lock_path}"
            ) from exc


class AutoIndexScheduler:
    def __init__(
        self,
        *,
        schedule: AutoIndexSchedule,
        state_store: FileAutoIndexSchedulerStateStore,
        execute: Callable[[], Awaitable[AutoIndexExecutionResult]],
        now: Callable[[], datetime] | None = None,
        sleep: Callable[[float], Awaitable[None]] | None = None,
        owner_id: str | None = None,
        claim_lease_seconds: float = _CLAIM_LEASE_SECONDS,
        claim_heartbeat_seconds: float = _CLAIM_HEARTBEAT_SECONDS,
    ) -> None:
        self.schedule = schedule
        self.state_store = state_store
        self._execute = execute
        self._now = now or (lambda: datetime.now(timezone.utc))
        self._sleep = sleep or asyncio.sleep
        self._owner_id = owner_id or uuid.uuid4().hex
        self._claim_lease_seconds = max(1.0, float(claim_lease_seconds))
        self._claim_heartbeat_seconds = max(
            0.05,
            min(
                float(claim_heartbeat_seconds),
                self._claim_lease_seconds / 2.0,
            ),
        )

    async def run_forever(
        self,
        *,
        tick_guard: Callable[[Callable[[], Awaitable[str]]], Callable[[], Awaitable[str | None]]] | None = None,
    ) -> None:
        logger.info(
            "Auto index scheduler started. owner=kumc enabled=%s time=%s "
            "weekdays=%s catch_up_minutes=%s",
            self.schedule.enabled,
            self.schedule.scheduled_time,
            self.schedule.weekdays,
            self.schedule.catch_up_window_minutes,
        )
        if not self.schedule.enabled:
            logger.info("Auto index scheduler is disabled.")
            return
        # Include claim, heartbeats, job and final state write in one admission.
        tick = self.tick if tick_guard is None else tick_guard(self.tick)
        while True:
            await tick()
            await self._sleep(self.schedule.poll_interval_seconds)

    async def tick(self) -> str:
        now = _require_aware(self._now()).astimezone(timezone.utc)
        slot = self.schedule.due_slot(now) if self.schedule.enabled else None
        claim = self.state_store.claim(
            slot=slot,
            now=now,
            owner_id=self._owner_id,
            lease_seconds=self._claim_lease_seconds,
        )
        if claim is None:
            return "idle"

        logger.info(
            "Auto index slot claimed. slot=%s attempt=%s",
            claim.idempotency_key,
            claim.attempt_count,
        )
        try:
            result = await self._execute_with_heartbeat(claim)
        except asyncio.CancelledError:
            try:
                self.state_store.mark_failed(
                    claim,
                    now=_require_aware(self._now()).astimezone(timezone.utc),
                    error_code="scheduler_cancelled",
                    retryable=True,
                    retry_delay=self.schedule.retry_delay(
                        attempt_count=claim.attempt_count
                    ),
                )
            except AutoIndexSchedulerStateError:
                logger.exception(
                    "Unable to persist cancelled scheduler claim. slot=%s",
                    claim.idempotency_key,
                )
            raise
        except AutoIndexSchedulerStateError:
            raise
        except Exception as exc:
            logger.exception(
                "Scheduled index executor raised an exception. slot=%s",
                claim.idempotency_key,
            )
            result = AutoIndexExecutionResult.retry(
                f"executor_exception:{type(exc).__name__}"
            )

        completed_at = _require_aware(self._now()).astimezone(timezone.utc)
        if result.succeeded:
            self.state_store.mark_succeeded(claim, now=completed_at)
            logger.info(
                "Auto index slot succeeded. slot=%s attempt=%s",
                claim.idempotency_key,
                claim.attempt_count,
            )
            return "succeeded"

        status = self.state_store.mark_failed(
            claim,
            now=completed_at,
            error_code=result.error_code or "index_build_failed",
            retryable=result.retryable,
            retry_delay=self.schedule.retry_delay(attempt_count=claim.attempt_count),
        )
        logger.warning(
            "Auto index slot did not succeed. slot=%s attempt=%s status=%s error=%s",
            claim.idempotency_key,
            claim.attempt_count,
            status,
            result.error_code or "index_build_failed",
        )
        return status

    async def _execute_with_heartbeat(
        self,
        claim: SchedulerClaim,
    ) -> AutoIndexExecutionResult:
        task = asyncio.create_task(self._execute())
        try:
            while True:
                done, _ = await asyncio.wait(
                    {task},
                    timeout=self._claim_heartbeat_seconds,
                )
                if task in done:
                    result = task.result()
                    if not isinstance(result, AutoIndexExecutionResult):
                        raise TypeError(
                            "Scheduled index executor must return "
                            "AutoIndexExecutionResult"
                        )
                    return result
                self.state_store.renew_claim(
                    claim,
                    now=_require_aware(self._now()).astimezone(timezone.utc),
                    lease_seconds=self._claim_lease_seconds,
                )
        except asyncio.CancelledError:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
            raise
        except Exception:
            if not task.done():
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
            raise


def _state_slots(state: dict[str, object]) -> dict[str, object]:
    slots = state.get("slots")
    if not isinstance(slots, dict):
        raise AutoIndexSchedulerStateError("Scheduler state slots must be an object")
    return slots


def _parse_hhmm(value: str) -> tuple[int, int]:
    parts = str(value or "").split(":")
    if len(parts) != 2:
        raise ValueError("auto_index_time must use HH:MM format")
    try:
        hour = int(parts[0])
        minute = int(parts[1])
    except ValueError as exc:
        raise ValueError("auto_index_time must use HH:MM format") from exc
    if not 0 <= hour <= 23 or not 0 <= minute <= 59:
        raise ValueError("auto_index_time is outside the valid time range")
    return hour, minute


def _require_aware(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("Scheduler clock must return a timezone-aware datetime")
    return value


def _format_datetime(value: datetime) -> str:
    normalized = _require_aware(value).astimezone(timezone.utc)
    return normalized.isoformat(timespec="seconds").replace("+00:00", "Z")


def _parse_optional_datetime(value: object, *, field: str) -> datetime | None:
    if value in (None, ""):
        return None
    if not isinstance(value, str):
        raise AutoIndexSchedulerStateError(f"Invalid scheduler datetime: {field}")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise AutoIndexSchedulerStateError(
            f"Invalid scheduler datetime: {field}"
        ) from exc
    try:
        return _require_aware(parsed).astimezone(timezone.utc)
    except ValueError as exc:
        raise AutoIndexSchedulerStateError(
            f"Invalid scheduler datetime: {field}"
        ) from exc


def _parse_attempt_count(value: object) -> int:
    try:
        parsed = int(value or 0)
    except (TypeError, ValueError) as exc:
        raise AutoIndexSchedulerStateError(
            "Invalid scheduler attempt count"
        ) from exc
    if parsed < 0:
        raise AutoIndexSchedulerStateError("Invalid scheduler attempt count")
    return parsed


def _sanitize_error_code(value: str) -> str:
    normalized = _ERROR_CODE_PATTERN.sub("_", str(value or "").strip())
    return (normalized or "unknown_error")[:160]


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
