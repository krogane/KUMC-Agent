from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from datetime import datetime
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from kumc_agent.domain.models.answer import Answer
from kumc_agent.cli import _build_parser
from kumc_agent.domain.models.retrieval import AccessContext
from kumc_agent.domain.ports.heavy_usage import (
    HeavyUsageDecision,
    HeavyUsageStoreError,
)
from kumc_agent.infra.openclaw.client import (
    OpenClawFailure,
    OpenClawResponse,
    OpenClawTurnResult,
)
from kumc_agent.infra.storage.heavy_usage import SQLiteHeavyUsageStore
from kumc_agent.frontends.console.repl import run_repl
from kumc_agent.usecases.chat.entry import ChatEntryRequest, ChatEntryUsecase

_JST = ZoneInfo("Asia/Tokyo")
_USER_ACCESS = AccessContext(user_id="user-1", guild_id="guild-1")


class _RecordingChatUsecase:
    def __init__(self, *, answer: Answer | None = None) -> None:
        self.requests = []
        self.answer = answer or Answer(text="ローカル回答", route="rag")

    def execute(self, request):  # noqa: ANN001, ANN201
        self.requests.append(request)
        if request.answer_stream_callback is not None:
            request.answer_stream_callback("部分回答")
        return self.answer


class _DisabledOpenClaw:
    enabled = False

    @staticmethod
    def run_turn(**kwargs):  # noqa: ANN003, ANN201
        raise AssertionError(f"disabled OpenClaw must not run: {kwargs}")


class _RecordingOpenClaw:
    enabled = True

    def __init__(self, *, succeed: bool = True) -> None:
        self.succeed = succeed
        self.calls: list[dict[str, object]] = []

    def run_turn(self, **kwargs):  # noqa: ANN003, ANN201
        self.calls.append(dict(kwargs))
        if not self.succeed:
            return OpenClawResponse(
                ok=False,
                failure=OpenClawFailure(reason="command_failed"),
            )
        return OpenClawResponse(
            ok=True,
            result=OpenClawTurnResult(
                text="OpenClaw回答",
                payload={"route": "openclaw", "sources": []},
            ),
        )


class _RecordingUsageStore:
    def __init__(
        self,
        *,
        allowed: bool = True,
        used: int = 1,
        failure: Exception | None = None,
    ) -> None:
        self.allowed = allowed
        self.used = used
        self.failure = failure
        self.calls: list[tuple[str, int]] = []

    def consume(self, *, principal_id: str, daily_limit: int) -> HeavyUsageDecision:
        self.calls.append((principal_id, daily_limit))
        if self.failure is not None:
            raise self.failure
        return HeavyUsageDecision(
            allowed=self.allowed,
            used=self.used,
            limit=daily_limit,
            usage_date="2026-08-23",
        )


class HeavyModeEntryTests(unittest.TestCase):
    def test_heavy_local_answer_and_stream_are_decorated_once(self) -> None:
        chat = _RecordingChatUsecase()
        usage = _RecordingUsageStore(used=3)
        streamed: list[str] = []
        usecase = ChatEntryUsecase(
            chat_usecase=chat,
            openclaw_client=_DisabledOpenClaw(),  # type: ignore[arg-type]
            heavy_usage_store=usage,
            heavy_daily_limit=20,
        )

        answer = usecase.execute(
            ChatEntryRequest(
                query="質問",
                access_context=_USER_ACCESS,
                force_heavy_mode=True,
                answer_stream_callback=streamed.append,
            )
        )

        notice = "heavyモードを使用しました。"
        self.assertTrue(answer.text.startswith(notice))
        self.assertEqual(answer.text.count(notice), 1)
        self.assertEqual(len(streamed), 1)
        self.assertTrue(streamed[0].startswith(notice))
        self.assertEqual(streamed[0].count(notice), 1)
        self.assertTrue(chat.requests[0].force_heavy_mode)
        self.assertEqual(usage.calls, [("user-1", 20)])
        self.assertTrue(answer.metadata["heavy_mode"])
        self.assertFalse(answer.metadata["heavy_quota_exempt"])
        self.assertEqual(answer.metadata["heavy_usage_used"], 3)
        self.assertEqual(answer.metadata["heavy_usage_limit"], 20)
        self.assertEqual(answer.metadata["heavy_usage_remaining"], 17)

    def test_accepted_heavy_empty_answer_still_has_notice(self) -> None:
        usecase = ChatEntryUsecase(
            chat_usecase=_RecordingChatUsecase(
                answer=Answer(text="", route="none")
            ),
            openclaw_client=_DisabledOpenClaw(),  # type: ignore[arg-type]
            heavy_usage_store=_RecordingUsageStore(),
        )

        answer = usecase.execute(
            ChatEntryRequest(
                query="質問",
                access_context=_USER_ACCESS,
                force_heavy_mode=True,
            )
        )

        self.assertEqual(answer.text, "heavyモードを使用しました。")

    def test_admin_is_quota_exempt_without_updating_store(self) -> None:
        chat = _RecordingChatUsecase()
        usage = _RecordingUsageStore()
        usecase = ChatEntryUsecase(
            chat_usecase=chat,
            openclaw_client=_DisabledOpenClaw(),  # type: ignore[arg-type]
            heavy_usage_store=usage,
        )

        answer = usecase.execute(
            ChatEntryRequest(
                query="質問",
                access_context=AccessContext.trusted_local(principal="local-cli"),
                force_heavy_mode=True,
            )
        )

        self.assertEqual(usage.calls, [])
        self.assertTrue(answer.metadata["heavy_mode"])
        self.assertTrue(answer.metadata["heavy_quota_exempt"])
        self.assertTrue(answer.text.startswith("heavyモードを使用しました。"))

    def test_fast_heavy_conflict_skips_quota_and_models(self) -> None:
        chat = _RecordingChatUsecase()
        usage = _RecordingUsageStore()
        openclaw = _RecordingOpenClaw()
        usecase = ChatEntryUsecase(
            chat_usecase=chat,
            openclaw_client=openclaw,  # type: ignore[arg-type]
            heavy_usage_store=usage,
        )

        answer = usecase.execute(
            ChatEntryRequest(
                query="質問",
                access_context=_USER_ACCESS,
                force_fast_mode=True,
                force_heavy_mode=True,
            )
        )

        self.assertEqual(
            answer.text,
            "fastモードとheavyモードは同時に指定できません。",
        )
        self.assertEqual(answer.metadata["reason"], "fast_heavy_mode_conflict")
        self.assertEqual(usage.calls, [])
        self.assertEqual(chat.requests, [])
        self.assertEqual(openclaw.calls, [])

    def test_fast_heavy_conflict_takes_precedence_over_empty_query(self) -> None:
        chat = _RecordingChatUsecase()
        usage = _RecordingUsageStore()
        usecase = ChatEntryUsecase(
            chat_usecase=chat,
            openclaw_client=_DisabledOpenClaw(),  # type: ignore[arg-type]
            heavy_usage_store=usage,
        )

        answer = usecase.execute(
            ChatEntryRequest(
                query="",
                access_context=_USER_ACCESS,
                force_fast_mode=True,
                force_heavy_mode=True,
            )
        )

        self.assertEqual(
            answer.text,
            "fastモードとheavyモードは同時に指定できません。",
        )
        self.assertEqual(usage.calls, [])
        self.assertEqual(chat.requests, [])

    def test_empty_heavy_query_does_not_consume_quota(self) -> None:
        usage = _RecordingUsageStore()
        chat = _RecordingChatUsecase()
        usecase = ChatEntryUsecase(
            chat_usecase=chat,
            openclaw_client=_DisabledOpenClaw(),  # type: ignore[arg-type]
            heavy_usage_store=usage,
        )

        answer = usecase.execute(
            ChatEntryRequest(
                query="   ",
                access_context=_USER_ACCESS,
                force_heavy_mode=True,
            )
        )

        self.assertEqual(answer.metadata["reason"], "empty_query")
        self.assertEqual(answer.metadata["heavy_usage_limit"], 20)
        self.assertEqual(answer.metadata["heavy_rejection_reason"], "empty_query")
        self.assertEqual(usage.calls, [])
        self.assertEqual(chat.requests, [])

    def test_normal_answer_has_non_heavy_metadata_without_quota_use(self) -> None:
        usage = _RecordingUsageStore()
        usecase = ChatEntryUsecase(
            chat_usecase=_RecordingChatUsecase(),
            openclaw_client=_DisabledOpenClaw(),  # type: ignore[arg-type]
            heavy_usage_store=usage,
        )

        answer = usecase.execute(
            ChatEntryRequest(query="質問", access_context=_USER_ACCESS)
        )

        self.assertFalse(answer.metadata["heavy_mode_requested"])
        self.assertFalse(answer.metadata["heavy_mode"])
        self.assertFalse(answer.metadata["heavy_quota_exempt"])
        self.assertIsNone(answer.metadata["heavy_usage_used"])
        self.assertEqual(answer.metadata["heavy_usage_limit"], 20)
        self.assertIsNone(answer.metadata["heavy_rejection_reason"])
        self.assertEqual(usage.calls, [])

    def test_limit_and_store_failure_fail_closed_without_model_call(self) -> None:
        for usage, expected_route in (
            (_RecordingUsageStore(allowed=False, used=20), "heavy_limit"),
            (_RecordingUsageStore(failure=OSError("broken")), "heavy_unavailable"),
        ):
            with self.subTest(route=expected_route):
                chat = _RecordingChatUsecase()
                openclaw = _RecordingOpenClaw()
                usecase = ChatEntryUsecase(
                    chat_usecase=chat,
                    openclaw_client=openclaw,  # type: ignore[arg-type]
                    heavy_usage_store=usage,
                )

                answer = usecase.execute(
                    ChatEntryRequest(
                        query="質問",
                        access_context=_USER_ACCESS,
                        force_heavy_mode=True,
                    )
                )

                self.assertEqual(answer.route, expected_route)
                self.assertFalse(answer.text.startswith("heavyモードを使用しました。"))
                if expected_route == "heavy_limit":
                    self.assertEqual(
                        answer.text,
                        "本日のheavyモードの使用上限（20回）に達しました。"
                        "翌日0:00（JST）以降に再度お試しください。",
                    )
                self.assertEqual(chat.requests, [])
                self.assertEqual(openclaw.calls, [])

    def test_heavy_overrides_openclaw_model_without_exposing_flag(self) -> None:
        usage = _RecordingUsageStore()
        openclaw = _RecordingOpenClaw()
        usecase = ChatEntryUsecase(
            chat_usecase=_RecordingChatUsecase(),
            openclaw_client=openclaw,  # type: ignore[arg-type]
            heavy_usage_store=usage,
            heavy_openclaw_model="openai/gpt-6.1-sol",
        )

        answer = usecase.execute(
            ChatEntryRequest(
                query="質問",
                access_context=_USER_ACCESS,
                force_heavy_mode=True,
            )
        )
        usecase.execute(
            ChatEntryRequest(
                query="次の質問",
                access_context=_USER_ACCESS,
                history_scope="default",
            )
        )

        self.assertEqual(len(openclaw.calls), 2)
        self.assertEqual(
            openclaw.calls[0]["model_override"],
            "openai/gpt-6.1-sol",
        )
        user_context = openclaw.calls[0]["user_context"]
        self.assertIsInstance(user_context, dict)
        self.assertNotIn("force_heavy_mode", user_context)
        self.assertNotIn("model_override", openclaw.calls[1])
        next_context = openclaw.calls[1]["user_context"]
        self.assertIsInstance(next_context, dict)
        self.assertEqual(
            next_context["routing_history"][0]["assistant"],
            "OpenClaw回答",
        )
        self.assertTrue(answer.text.startswith("heavyモードを使用しました。"))

        self.assertEqual(openclaw.calls[0]["reasoning_effort_override"], "high")
        self.assertNotIn("reasoning_effort_override", openclaw.calls[1])

    def test_openclaw_failure_keeps_heavy_for_one_fallback_and_one_quota_use(self) -> None:
        chat = _RecordingChatUsecase()
        usage = _RecordingUsageStore()
        usecase = ChatEntryUsecase(
            chat_usecase=chat,
            openclaw_client=_RecordingOpenClaw(succeed=False),  # type: ignore[arg-type]
            heavy_usage_store=usage,
        )

        answer = usecase.execute(
            ChatEntryRequest(
                query="質問",
                access_context=_USER_ACCESS,
                force_heavy_mode=True,
            )
        )

        self.assertEqual(len(usage.calls), 1)
        self.assertEqual(len(chat.requests), 1)
        self.assertTrue(chat.requests[0].force_heavy_mode)
        self.assertTrue(answer.metadata["openclaw_fallback"])
        self.assertEqual(answer.text.count("heavyモードを使用しました。"), 1)


class SQLiteHeavyUsageStoreTests(unittest.TestCase):
    def test_user_separation_restart_persistence_and_jst_reset(self) -> None:
        current = [datetime(2026, 8, 23, 23, 59, tzinfo=_JST)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "heavy.sqlite3"
            store = SQLiteHeavyUsageStore(path, now=lambda: current[0])
            self.assertTrue(store.consume(principal_id="a", daily_limit=2).allowed)
            self.assertTrue(store.consume(principal_id="a", daily_limit=2).allowed)
            self.assertFalse(store.consume(principal_id="a", daily_limit=2).allowed)
            self.assertTrue(store.consume(principal_id="b", daily_limit=2).allowed)

            restarted = SQLiteHeavyUsageStore(path, now=lambda: current[0])
            self.assertFalse(
                restarted.consume(principal_id="a", daily_limit=2).allowed
            )

            current[0] = datetime(2026, 8, 24, 0, 0, tzinfo=_JST)
            reset = restarted.consume(principal_id="a", daily_limit=2)
            self.assertTrue(reset.allowed)
            self.assertEqual(reset.used, 1)
            self.assertEqual(reset.usage_date, "2026-08-24")

    def test_parallel_consumption_never_exceeds_limit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SQLiteHeavyUsageStore(Path(tmp) / "heavy.sqlite3")
            with ThreadPoolExecutor(max_workers=21) as executor:
                decisions = list(
                    executor.map(
                        lambda _: store.consume(
                            principal_id="same-discord-user",
                            daily_limit=20,
                        ),
                        range(21),
                    )
                )

        self.assertEqual(sum(decision.allowed for decision in decisions), 20)
        self.assertEqual(sum(not decision.allowed for decision in decisions), 1)
        self.assertEqual(max(decision.used for decision in decisions), 20)

    def test_storage_failure_is_reported_as_quota_store_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            blocked_parent = Path(tmp) / "not-a-directory"
            blocked_parent.write_text("blocked", encoding="utf-8")
            store = SQLiteHeavyUsageStore(blocked_parent / "heavy.sqlite3")

            with self.assertRaises(HeavyUsageStoreError):
                store.consume(principal_id="user", daily_limit=20)


class HeavyModeConsoleTests(unittest.TestCase):
    def test_cli_chat_accepts_heavy_flag(self) -> None:
        args = _build_parser().parse_args(
            ["chat", "--heavy", "--query", "質問"]
        )
        self.assertTrue(args.heavy)
        self.assertEqual(args.query, "質問")

    def test_repl_uses_configured_prefix_and_trusted_local_access(self) -> None:
        chat = _RecordingChatUsecase()
        context = SimpleNamespace(
            config=SimpleNamespace(
                heavy=SimpleNamespace(command_prefix="/deep")
            ),
            chat_entry=chat,
        )
        with (
            patch("builtins.input", side_effect=["/deep 質問", "exit"]),
            redirect_stdout(io.StringIO()),
        ):
            run_repl(context)  # type: ignore[arg-type]

        self.assertEqual(len(chat.requests), 1)
        request = chat.requests[0]
        self.assertEqual(request.query, "質問")
        self.assertTrue(request.force_heavy_mode)
        self.assertTrue(request.access_context.is_admin)


if __name__ == "__main__":
    unittest.main()
