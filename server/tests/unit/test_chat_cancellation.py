from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import sys
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from kumc_agent.domain.cancellation import CancellationToken, OperationCancelled
from kumc_agent.domain.models.answer import Answer
from kumc_agent.domain.models.retrieval import AccessContext
from kumc_agent.infra.openclaw.client import OpenClawResponse, OpenClawTurnResult
from kumc_agent.usecases.chat.entry import ChatEntryRequest, ChatEntryUsecase

_TEST_ACCESS = AccessContext.trusted_local(principal="test")


class _DisabledOpenClaw:
    enabled = False


class _CancellingChatUsecase:
    def execute(self, request):  # noqa: ANN001
        request.cancel_token.cancel()
        return Answer(text="late answer", route="rag")


class _UnexpectedChatUsecase:
    def execute(self, request):  # noqa: ANN001
        raise AssertionError(f"fallback should not run: {request}")


class _CancellingOpenClaw:
    enabled = True

    def run_turn(
        self,
        *,
        query,
        session_id,
        user_context,
        cancel_token,
    ):  # noqa: ANN001
        _ = query, session_id, user_context
        cancel_token.cancel()
        return OpenClawResponse(
            ok=True,
            result=OpenClawTurnResult(text="late answer", payload={}),
        )


class _UnexpectedOpenClaw:
    enabled = True

    def run_turn(self, **kwargs):  # noqa: ANN003
        raise AssertionError(f"OpenClaw should not run: {kwargs}")


class ChatCancellationTests(unittest.TestCase):
    def test_cancel_waits_until_irreversible_commit_finishes(self) -> None:
        token = CancellationToken()
        cancel_started = threading.Event()
        cancel_finished = threading.Event()

        def request_cancel() -> None:
            cancel_started.set()
            token.cancel()
            cancel_finished.set()

        thread = threading.Thread(target=request_cancel)
        with token.commit_guard():
            thread.start()
            self.assertTrue(cancel_started.wait(timeout=1.0))
            self.assertFalse(cancel_finished.wait(timeout=0.05))
            self.assertFalse(token.is_cancelled)

        thread.join(timeout=1.0)
        self.assertFalse(thread.is_alive())
        self.assertTrue(cancel_finished.is_set())
        self.assertTrue(token.is_cancelled)

    def test_waiting_for_openclaw_session_lock_is_cancellable(self) -> None:
        token = CancellationToken()
        entry = ChatEntryUsecase(
            chat_usecase=_UnexpectedChatUsecase(),  # type: ignore[arg-type]
            openclaw_client=_UnexpectedOpenClaw(),  # type: ignore[arg-type]
        )
        from kumc_agent.domain.policies.history_scope import scoped_history_key
        lock = entry._openclaw_execution_lock(  # noqa: SLF001
            session_id=scoped_history_key("guild:1", _TEST_ACCESS)
        )
        executor = ThreadPoolExecutor(max_workers=1)
        lock.acquire()
        try:
            future = executor.submit(
                entry.execute,
                ChatEntryRequest(
                    query="question",
                    access_context=_TEST_ACCESS,
                    history_scope="guild:1",
                    cancel_token=token,
                ),
            )
            time.sleep(0.02)
            token.cancel()
            with self.assertRaises(OperationCancelled):
                future.result(timeout=1.0)
        finally:
            lock.release()
            executor.shutdown(wait=True)

    def test_local_late_result_is_discarded(self) -> None:
        token = CancellationToken()
        entry = ChatEntryUsecase(
            chat_usecase=_CancellingChatUsecase(),  # type: ignore[arg-type]
            openclaw_client=_DisabledOpenClaw(),  # type: ignore[arg-type]
        )

        with self.assertRaises(OperationCancelled):
            entry.execute(
                ChatEntryRequest(
                    query="question",
                    access_context=_TEST_ACCESS,
                    cancel_token=token,
                )
            )

    def test_openclaw_late_result_does_not_commit_history_or_fallback(self) -> None:
        token = CancellationToken()
        entry = ChatEntryUsecase(
            chat_usecase=_UnexpectedChatUsecase(),  # type: ignore[arg-type]
            openclaw_client=_CancellingOpenClaw(),  # type: ignore[arg-type]
        )

        with self.assertRaises(OperationCancelled):
            entry.execute(
                ChatEntryRequest(
                    query="question",
                    access_context=_TEST_ACCESS,
                    history_scope="guild:1",
                    cancel_token=token,
                )
            )

        self.assertEqual(entry._openclaw_histories, {})  # noqa: SLF001


if __name__ == "__main__":
    unittest.main()
