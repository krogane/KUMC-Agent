from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from pathlib import Path
import sqlite3
from zoneinfo import ZoneInfo

from kumc_agent.domain.ports.heavy_usage import (
    HeavyUsageDecision,
    HeavyUsageStoreError,
)

_JST = ZoneInfo("Asia/Tokyo")


class SQLiteHeavyUsageStore:
    """Persistent, process-safe daily quota store for heavy-mode requests."""

    def __init__(
        self,
        path: Path,
        *,
        now: Callable[[], datetime] | None = None,
        busy_timeout_seconds: float = 5.0,
    ) -> None:
        self._path = Path(path)
        self._now = now or (lambda: datetime.now(_JST))
        self._busy_timeout_seconds = max(0.1, float(busy_timeout_seconds))

    def consume(self, *, principal_id: str, daily_limit: int) -> HeavyUsageDecision:
        principal = str(principal_id or "").strip()
        if not principal:
            raise HeavyUsageStoreError("Heavy usage principal is empty")
        try:
            limit = int(daily_limit)
        except (TypeError, ValueError) as exc:
            raise HeavyUsageStoreError("Heavy daily limit must be an integer") from exc
        if limit <= 0:
            raise HeavyUsageStoreError("Heavy daily limit must be greater than zero")

        try:
            now = self._now()
            if now.tzinfo is None:
                now = now.replace(tzinfo=_JST)
            usage_date = now.astimezone(_JST).date().isoformat()
            updated_at = now.astimezone(_JST).isoformat()
        except Exception as exc:
            raise HeavyUsageStoreError("Unable to resolve the heavy usage date") from exc

        connection: sqlite3.Connection | None = None
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            connection = sqlite3.connect(
                self._path,
                timeout=self._busy_timeout_seconds,
                isolation_level=None,
            )
            connection.execute(
                f"PRAGMA busy_timeout = {int(self._busy_timeout_seconds * 1000)}"
            )
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS heavy_usage (
                    principal_id TEXT NOT NULL,
                    usage_date TEXT NOT NULL,
                    used_count INTEGER NOT NULL CHECK (used_count >= 0),
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (principal_id, usage_date)
                )
                """
            )
            row = connection.execute(
                """
                SELECT used_count
                FROM heavy_usage
                WHERE principal_id = ? AND usage_date = ?
                """,
                (principal, usage_date),
            ).fetchone()
            used = 0 if row is None else int(row[0])
            allowed = used < limit
            if allowed:
                used += 1
                connection.execute(
                    """
                    INSERT INTO heavy_usage(
                        principal_id,
                        usage_date,
                        used_count,
                        updated_at
                    ) VALUES (?, ?, ?, ?)
                    ON CONFLICT(principal_id, usage_date) DO UPDATE SET
                        used_count = excluded.used_count,
                        updated_at = excluded.updated_at
                    """,
                    (principal, usage_date, used, updated_at),
                )
            connection.commit()
            return HeavyUsageDecision(
                allowed=allowed,
                used=used,
                limit=limit,
                usage_date=usage_date,
            )
        except (OSError, sqlite3.Error, ValueError) as exc:
            if connection is not None:
                try:
                    connection.rollback()
                except sqlite3.Error:
                    pass
            raise HeavyUsageStoreError("Unable to update heavy usage quota") from exc
        finally:
            if connection is not None:
                connection.close()
