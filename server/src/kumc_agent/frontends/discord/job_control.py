from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Literal, Protocol

from kumc_agent.domain.cancellation import CancellationToken

DiscordJobKind = Literal["chat", "index", "eval"]


class TaskState(Protocol):
    def done(self) -> bool:
        ...


@dataclass
class ManagedDiscordJob:
    kind: DiscordJobKind
    cancellation: CancellationToken
    owner_user_id: str = ""
    channel_id: int | None = None
    task: TaskState | None = None

    @property
    def is_running(self) -> bool:
        return self.task is not None and not self.task.done()

    def can_be_stopped_by(
        self,
        *,
        requester_user_id: str,
        maintenance_authorized: bool,
    ) -> bool:
        if maintenance_authorized:
            return True
        if self.kind != "chat":
            return False
        requester = str(requester_user_id or "").strip()
        owner = str(self.owner_user_id or "").strip()
        return bool(requester and owner and requester == owner)


class StopRequestStatus(str, Enum):
    ACCEPTED = "accepted"
    ALREADY_REQUESTED = "already_requested"
    DENIED = "denied"
    NOT_RUNNING = "not_running"


def request_job_cancellation(
    job: ManagedDiscordJob | None,
    *,
    requester_user_id: str,
    maintenance_authorized: bool,
) -> StopRequestStatus:
    if job is None or not job.is_running:
        return StopRequestStatus.NOT_RUNNING
    if not job.can_be_stopped_by(
        requester_user_id=requester_user_id,
        maintenance_authorized=maintenance_authorized,
    ):
        return StopRequestStatus.DENIED
    if job.cancellation.is_cancelled:
        return StopRequestStatus.ALREADY_REQUESTED
    job.cancellation.cancel()
    return StopRequestStatus.ACCEPTED
