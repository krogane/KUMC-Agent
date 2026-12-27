from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from kumc_agent.config.load import ConfigLoadError
from kumc_agent.frontends.discord import app as discord_app
from kumc_agent.frontends.discord.app import _check_discord_startup
from kumc_agent.runtime.container import build_runtime_context
from kumc_agent.runtime.ownership import OpenClawOwnershipConflictError
from kumc_agent.utils.migrate_summary_dir import summary_chunk_dir


class StartupSafetyTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.ops = self.root / "configs" / "ops"
        shutil.copytree(ROOT / "tests" / "fixtures" / "ops", self.ops)
        env = patch.dict(os.environ, {
            "HOME": str(self.root),
            "KUMC_DISCORD_BOT_TOKEN": "dummy",
            "KUMC_GEMINI_API_KEY": "dummy",
            "KUMC_DRIVE_FOLDER_ID": "dummy",
        }, clear=True)
        env.start()
        self.addCleanup(env.stop)
        self.chunks = self.root / "data" / "chunks"
        self.old = self.chunks / "summery_chunk"
        self.current = self.chunks / "summary_chunk"
        self.old.mkdir(parents=True)
        self.sample = self.old / "sample.jsonl"
        self.sample.write_text(json.dumps({
            "document_id": "sample",
            "text": "fixture",
            "metadata": {"source_file_name": "sample", "parent_chunk_id": 1},
        }), encoding="utf-8")
        self.before = (self.sample.stat().st_ino, self.sample.read_bytes())

    def assert_preserved(self):
        self.assertEqual((self.sample.stat().st_ino, self.sample.read_bytes()), self.before)
        self.assertFalse(self.current.exists())

    def test_conflict_precedes_runtime_construction_and_logging(self):
        policy = self.root / ".openclaw" / "openclaw.json"
        policy.parent.mkdir()
        policy.write_text(json.dumps({"channels": {"discord": {"enabled": True}}}))
        with (
            patch("kumc_agent.runtime.container.DiscordLifecycleStore") as store,
            patch("kumc_agent.frontends.discord.app.configure_logging") as log,
        ):
            with self.assertRaises(OpenClawOwnershipConflictError):
                build_runtime_context(base_dir=self.root, before_initialize=_check_discord_startup)
            store.assert_not_called()
            log.assert_not_called()
        self.assert_preserved()

    def test_missing_token_precedes_runtime_construction(self):
        del os.environ["KUMC_DISCORD_BOT_TOKEN"]
        with patch("kumc_agent.runtime.container.DiscordLifecycleStore") as store:
            with self.assertRaisesRegex(RuntimeError, "BOT_TOKEN"):
                build_runtime_context(base_dir=self.root, before_initialize=_check_discord_startup)
            store.assert_not_called()
        self.assert_preserved()

    def test_entry_uses_fixture_and_preserves_data_when_login_fails(self):
        def isolated_context(**kwargs):
            return build_runtime_context(base_dir=self.root, **kwargs)

        with (
            patch.object(discord_app, "build_runtime_context", side_effect=isolated_context),
            patch.object(discord_app, "configure_logging"),
            patch("discord.Client") as client,
        ):
            client.return_value.run.side_effect = ConnectionError("simulated login failure")
            with self.assertRaisesRegex(ConnectionError, "simulated login failure"):
                discord_app.main()
            client.return_value.run.assert_called_once_with("dummy", log_handler=None)
            registered = {call.args[0].__name__ for call in client.return_value.event.call_args_list}
            self.assertEqual(registered, {"on_ready", "on_interaction", "on_message"})
        self.assert_preserved()

    def test_missing_configuration_does_not_move_data(self):
        (self.ops / "model.yaml").unlink()
        with self.assertRaises(ConfigLoadError):
            build_runtime_context(base_dir=self.root, before_initialize=_check_discord_startup)
        self.assert_preserved()

    def test_legacy_read_and_new_snapshot_use_their_own_layouts(self):
        ctx = build_runtime_context(base_dir=self.root)
        self.addCleanup(ctx.close)
        service = ctx.build_index._indexing_service
        self.assertEqual(service._summary_dir, self.old)
        summary = ctx.chat_answer._rag_service._summary_chunk_map_cached("test", self.chunks)
        self.assertEqual(summary[("", "sample", 1)][0].text, "fixture")
        staged = self.root / "test-stage"
        with service._artifact_output_paths(staged):
            self.assertEqual(service._summary_dir, staged / "chunks" / "summary_chunk")
            self.assertEqual(service._summary_docs_dir, service._summary_dir / "docs")
        self.assertEqual(service._summary_dir, self.old)
        self.assert_preserved()

    def test_current_layout_wins_without_merging_or_overwriting(self):
        self.current.mkdir()
        self.assertEqual(summary_chunk_dir(self.chunks), self.current)
        self.assertEqual(self.sample.read_bytes(), self.before[1])
        self.assertEqual(list(self.current.iterdir()), [])

    def test_legacy_symlink_is_not_followed(self):
        other = self.root / "other"
        other.mkdir()
        (other / "summery_chunk").symlink_to(self.old, target_is_directory=True)
        with self.assertRaises(ValueError):
            summary_chunk_dir(other)
        self.assert_preserved()
