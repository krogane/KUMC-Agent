from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import kumc_agent.frontends.discord.app as discord_app
from kumc_agent.domain.cancellation import OperationCancelled
from kumc_agent.domain.models.answer import Answer


class _FakeSentMessage:
    def __init__(self, *, channel: "_FakeChannel", content: str) -> None:
        self._channel = channel
        self.content = content

    async def edit(self, *, content: str) -> "_FakeSentMessage":
        self.content = content
        self._channel.edits.append(content)
        return self


class _FakeChannel:
    def __init__(self) -> None:
        self.id = 123
        self.name = "質問"
        self.parent_id = None
        self.messages: list[tuple[str, bool]] = []
        self.edits: list[str] = []

    async def send(
        self,
        text: str,
        *,
        silent: bool = False,
    ) -> _FakeSentMessage:
        self.messages.append((text, silent))
        return _FakeSentMessage(channel=self, content=text)


class _FakeDiscordClient:
    def __init__(self, *, message: object) -> None:
        self.user = SimpleNamespace(id=999)
        self._message = message
        self._events: dict[str, object] = {}

    def event(self, callback):  # noqa: ANN001
        self._events[callback.__name__] = callback
        return callback

    def run(self, token: str, *, log_handler: object = None) -> None:
        del token
        del log_handler

        async def _run_message() -> None:
            callback = self._events["on_message"]
            await callback(self._message)
            current = asyncio.current_task()
            pending = [
                task
                for task in asyncio.all_tasks()
                if task is not current and not task.done()
            ]
            if pending:
                await asyncio.gather(*pending)

        asyncio.run(_run_message())


class _ProgressReportingChatEntry:
    def execute(self, request):  # noqa: ANN001
        for stage in ("openclaw", "rag", "rag_result_check"):
            request.progress_callback(stage)
        request.answer_stream_callback("逐")
        time.sleep(0.01)
        request.answer_stream_callback("逐次回答")
        return Answer(text="逐次回答", route="rag", sources=[], metadata={})


class _CancelledChatEntry:
    def execute(self, request):  # noqa: ANN001
        request.answer_stream_callback("未完の回答断片")
        time.sleep(0.01)
        raise OperationCancelled("cancelled")


class _LongAnswerChatEntry:
    def __init__(self, answer: str) -> None:
        self._answer = answer

    def execute(self, request):  # noqa: ANN001
        request.answer_stream_callback(self._answer)
        return Answer(text=self._answer, route="rag", sources=[], metadata={})


class DiscordChatProgressTests(unittest.TestCase):
    def _run_discord(
        self,
        *,
        chat_entry: object,
        answer_record_log_path: Path | None = None,
    ) -> _FakeChannel:
        channel = _FakeChannel()
        message = SimpleNamespace(
            id=456,
            created_at=datetime(2026, 10, 20, 12, tzinfo=timezone.utc),
            author=SimpleNamespace(
                id=42,
                bot=False,
                roles=[],
                display_name="質問者",
                name="member",
            ),
            guild=SimpleNamespace(id=1),
            channel=channel,
            content="/ai 質問です",
        )
        client = _FakeDiscordClient(message=message)
        intents = SimpleNamespace(message_content=False)
        fake_discord = SimpleNamespace(
            Intents=SimpleNamespace(default=lambda: intents),
            Client=lambda **kwargs: client,
            InteractionType=SimpleNamespace(application_command=1),
        )
        context = SimpleNamespace(
            config=SimpleNamespace(
                base_dir=ROOT,
                app=SimpleNamespace(
                    log_level="INFO",
                    command_prefix="/ai",
                    index_command_prefix="/ai build-index",
                    data_dir=ROOT / "data",
                    max_input_characters=1_000,
                ),
                rag=SimpleNamespace(
                    history=SimpleNamespace(
                        special_channel_names=["質問"],
                    ),
                ),
                scheduler=SimpleNamespace(),
                security=SimpleNamespace(
                    maintenance_command_author_ids=[42],
                    discord_question_guild_allow_list=[],
                ),
                integrations=SimpleNamespace(
                    discord=SimpleNamespace(
                        bot_token="test-token",
                        stream_edit_interval_seconds=0.0,
                    ),
                ),
                ops=SimpleNamespace(
                    answer_record_log_enabled=answer_record_log_path is not None,
                    answer_record_log_path=answer_record_log_path,
                ),
            ),
            chat_entry=chat_entry,
        )
        state_store = Mock()

        with (
            patch.dict(sys.modules, {"discord": fake_discord}),
            patch.object(
                discord_app,
                "build_runtime_context",
                return_value=context,
            ),
            patch.object(discord_app, "configure_logging"),
            patch.object(
                discord_app,
                "assert_kumc_runtime_ownership",
                return_value=SimpleNamespace(
                    checked_config_paths=[],
                    checked_cron_paths=[],
                ),
            ),
            patch.object(
                discord_app.AutoIndexSchedule,
                "from_config",
                return_value=SimpleNamespace(),
            ),
            patch.object(
                discord_app,
                "FileAutoIndexSchedulerStateStore",
                return_value=state_store,
            ),
        ):
            discord_app.main()
        return channel

    def test_progress_messages_use_silent_tag(self) -> None:
        self.assertEqual(
            discord_app._CHAT_PROGRESS_MESSAGES,
            {
                "openclaw": "エージェントが考えています...",
                "rag": "KUMCデータベースを検索...",
                "rag_result_check": "検索結果を確認...",
            },
        )

    def test_chat_edits_one_progress_message_with_streamed_answer(self) -> None:
        channel = self._run_discord(chat_entry=_ProgressReportingChatEntry())
        self.assertEqual(
            channel.messages,
            [("エージェントが考えています...", True)],
        )
        self.assertIn("逐", channel.edits)
        self.assertEqual(channel.edits[-1], "逐次回答")

    def test_cancel_replaces_partial_answer_on_same_message(self) -> None:
        channel = self._run_discord(chat_entry=_CancelledChatEntry())

        self.assertEqual(
            channel.messages,
            [("エージェントが考えています...", True)],
        )
        self.assertIn("未完の回答断片", channel.edits)
        self.assertEqual(channel.edits[-1], "回答生成を中止しました。")

    def test_long_answer_is_split_into_messages_within_discord_limit(self) -> None:
        answer = ("A" * 1_990) + "\n" + ("B" * 30)

        channel = self._run_discord(chat_entry=_LongAnswerChatEntry(answer))

        first_chunk = channel.edits[-1]
        continuation_chunks = [text for text, _silent in channel.messages[1:]]
        self.assertEqual(first_chunk + "".join(continuation_chunks), answer)
        self.assertTrue(continuation_chunks)
        self.assertTrue(
            all(
                len(chunk) <= discord_app._DISCORD_MESSAGE_MAX_CHARACTERS
                for chunk in [*channel.edits, *continuation_chunks]
            )
        )
        self.assertTrue(all(silent for _text, silent in channel.messages))

    def test_split_discord_message_hard_splits_unbroken_text(self) -> None:
        text = "x" * 4_001

        chunks = discord_app._split_discord_message(text)

        self.assertEqual([len(chunk) for chunk in chunks], [2_000, 2_000, 1])
        self.assertEqual("".join(chunks), text)

    def test_split_discord_message_never_includes_boundary_newline_in_chunk(self) -> None:
        text = ("x" * 2_000) + "\nnext"

        chunks = discord_app._split_discord_message(text)

        self.assertEqual([len(chunk) for chunk in chunks], [2_000, 5])
        self.assertEqual("".join(chunks), text)

    def test_answer_record_separates_ttft_and_total_time(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            record_path = Path(tmp) / "answer_records.jsonl"
            self._run_discord(
                chat_entry=_ProgressReportingChatEntry(),
                answer_record_log_path=record_path,
            )

            record = json.loads(record_path.read_text(encoding="utf-8").strip())

        self.assertIsInstance(record["ttft_seconds"], float)
        self.assertIsInstance(record["total_seconds"], float)
        self.assertGreaterEqual(record["ttft_seconds"], 0.0)
        self.assertGreaterEqual(record["total_seconds"], record["ttft_seconds"])


if __name__ == "__main__":
    unittest.main()
