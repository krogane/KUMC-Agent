from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from kumc_agent.domain.cancellation import CancellationToken
from kumc_agent.frontends.discord.job_control import (
    ManagedDiscordJob,
    StopRequestStatus,
    request_job_cancellation,
)


class _FakeTask:
    def __init__(self, *, done: bool = False) -> None:
        self._done = done
        self.cancel_called = False

    def done(self) -> bool:
        return self._done

    def cancel(self) -> None:
        self.cancel_called = True


class DiscordJobControlTests(unittest.TestCase):
    def test_chat_owner_can_request_stop_without_cancelling_outer_task(self) -> None:
        task = _FakeTask()
        job = ManagedDiscordJob(
            kind="chat",
            cancellation=CancellationToken(),
            owner_user_id="owner",
            channel_id=10,
            task=task,
        )

        status = request_job_cancellation(
            job,
            requester_user_id="owner",
            maintenance_authorized=False,
        )

        self.assertEqual(status, StopRequestStatus.ACCEPTED)
        self.assertTrue(job.cancellation.is_cancelled)
        self.assertFalse(task.cancel_called)
        self.assertTrue(job.is_running)

    def test_unrelated_user_cannot_stop_chat(self) -> None:
        job = ManagedDiscordJob(
            kind="chat",
            cancellation=CancellationToken(),
            owner_user_id="owner",
            task=_FakeTask(),
        )

        status = request_job_cancellation(
            job,
            requester_user_id="other",
            maintenance_authorized=False,
        )

        self.assertEqual(status, StopRequestStatus.DENIED)
        self.assertFalse(job.cancellation.is_cancelled)

    def test_global_jobs_require_maintenance_authorization(self) -> None:
        for kind in ("index", "eval"):
            with self.subTest(kind=kind):
                job = ManagedDiscordJob(
                    kind=kind,
                    cancellation=CancellationToken(),
                    task=_FakeTask(),
                )
                denied = request_job_cancellation(
                    job,
                    requester_user_id="user",
                    maintenance_authorized=False,
                )
                accepted = request_job_cancellation(
                    job,
                    requester_user_id="admin",
                    maintenance_authorized=True,
                )
                self.assertEqual(denied, StopRequestStatus.DENIED)
                self.assertEqual(accepted, StopRequestStatus.ACCEPTED)
                self.assertTrue(job.cancellation.is_cancelled)

    def test_repeated_and_finished_requests_are_distinguished(self) -> None:
        running = ManagedDiscordJob(
            kind="chat",
            cancellation=CancellationToken(),
            owner_user_id="owner",
            task=_FakeTask(),
        )
        running.cancellation.cancel()
        finished = ManagedDiscordJob(
            kind="chat",
            cancellation=CancellationToken(),
            owner_user_id="owner",
            task=_FakeTask(done=True),
        )

        self.assertEqual(
            request_job_cancellation(
                running,
                requester_user_id="owner",
                maintenance_authorized=False,
            ),
            StopRequestStatus.ALREADY_REQUESTED,
        )
        self.assertEqual(
            request_job_cancellation(
                finished,
                requester_user_id="owner",
                maintenance_authorized=False,
            ),
            StopRequestStatus.NOT_RUNNING,
        )


if __name__ == "__main__":
    unittest.main()
