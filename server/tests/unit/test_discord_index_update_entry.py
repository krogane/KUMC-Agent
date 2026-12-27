from __future__ import annotations

import asyncio
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import kumc_agent.frontends.discord.app as discord_app
from kumc_agent.usecases.indexing.update import UpdateIndexRequest


class _FakeChannel:
    def __init__(self) -> None:
        self.id = 123
        self.messages: list[str] = []

    async def send(self, text: str) -> None:
        self.messages.append(text)


class _FakeDiscordClient:
    def __init__(self, *, message: object) -> None:
        self.user = SimpleNamespace(id=999)
        self._message = message
        self._events: dict[str, object] = {}
        self.task_results: list[object] = []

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
                self.task_results.extend(await asyncio.gather(*pending))

        asyncio.run(_run_message())


class DiscordIndexUpdateEntryTests(unittest.TestCase):
    def _run_index_command(self, *, result: object):
        channel = _FakeChannel()
        message = SimpleNamespace(
            author=SimpleNamespace(id=42, bot=False),
            channel=channel,
            content="/ai build-index",
        )
        client = _FakeDiscordClient(message=message)
        intents = SimpleNamespace(message_content=False)
        fake_discord = SimpleNamespace(
            Intents=SimpleNamespace(default=lambda: intents),
            Client=lambda **kwargs: client,
            InteractionType=SimpleNamespace(application_command=1),
        )

        update_index = Mock()
        update_index.execute.return_value = result
        build_index = Mock()
        warmup = Mock()
        warmup.execute.return_value = SimpleNamespace(
            completed=1,
            skipped=0,
            failed=0,
        )
        context = SimpleNamespace(
            config=SimpleNamespace(
                base_dir=ROOT,
                app=SimpleNamespace(
                    log_level="INFO",
                    command_prefix="/ai",
                    index_command_prefix="/ai build-index",
                    data_dir=ROOT / "data",
                ),
                rag=SimpleNamespace(
                    history=SimpleNamespace(special_channel_names=[]),
                ),
                scheduler=SimpleNamespace(),
                security=SimpleNamespace(maintenance_command_author_ids=[42]),
                integrations=SimpleNamespace(
                    discord=SimpleNamespace(bot_token="test-token"),
                ),
            ),
            update_index=update_index,
            build_index=build_index,
            warmup=warmup,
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

        state_store.validate.assert_called_once_with()
        update_index.execute.assert_called_once()
        request = update_index.execute.call_args.args[0]
        self.assertIsInstance(request, UpdateIndexRequest)
        self.assertTrue(request.refresh_sources)
        self.assertFalse(request.full_rebuild)
        self.assertIsNone(request.stage_selection)
        self.assertTrue(request.allow_cancel)
        self.assertIsNotNone(request.cancel_event)
        build_index.execute.assert_not_called()
        self.assertEqual(1, len(client.task_results))
        self.assertTrue(client.task_results[0].succeeded)
        return channel.messages, warmup

    def test_skipped_update_reports_existing_snapshot_without_warmup(self) -> None:
        messages, warmup = self._run_index_command(
            result=SimpleNamespace(
                loaded_sources=0,
                documents=12,
                chunks=34,
                snapshot_id="existing-snapshot",
                status="skipped",
                published=False,
            )
        )

        warmup.execute.assert_not_called()
        self.assertEqual("インデックス更新を開始します。", messages[0])
        self.assertIn("変更はありませんでした", messages[1])
        self.assertIn("snapshot_id=existing-snapshot", messages[1])

    def test_published_update_runs_warmup_and_reports_counts(self) -> None:
        messages, warmup = self._run_index_command(
            result=SimpleNamespace(
                loaded_sources=2,
                documents=12,
                chunks=34,
                snapshot_id="new-snapshot",
                status="published",
                published=True,
            )
        )

        warmup.execute.assert_called_once()
        warmup_request = warmup.execute.call_args.args[0]
        self.assertEqual("index_update", warmup_request.trigger)
        self.assertEqual("インデックス更新を開始します。", messages[0])
        self.assertIn("インデックス更新が完了しました", messages[1])
        self.assertIn("loaded_sources=2", messages[1])
        self.assertIn("documents=12", messages[1])
        self.assertIn("chunks=34", messages[1])


if __name__ == "__main__":
    unittest.main()
