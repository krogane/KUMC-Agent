from __future__ import annotations

from datetime import datetime, timedelta, timezone
import asyncio
import importlib
import json
import sys
import tempfile
import types
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from kumc_agent.infra.loaders.discord_lifecycle import DiscordLifecycleStore
from kumc_agent.infra.indexing.output_sync import cleanup_stale_jsonl_outputs
from kumc_agent.utils.hashing import stable_hash


def _record(message_id: str, text: str, *, revision: str = "r1") -> dict[str, object]:
    return {
        "text": text,
        "metadata": {
            "guild_id": "1",
            "guild_name": "Guild",
            "channel_id": "10",
            "channel_name": "general",
            "source_type": "discord_message",
            "source_file_name": "discord/1/10",
            "message_id": message_id,
            "chunk_id": int(message_id),
            "message_timestamp": "2026-08-03T00:00:00+00:00",
            "source_revision": revision,
            "source_checksum": stable_hash(f"{message_id}:{text}:{revision}"),
            "author_id": "100",
            "author_name": "member",
            "index_status": "active",
            "access_scope": {
                "visibility": "allowed_guilds",
                "source_guild_id": "1",
            },
        },
    }


def _guild_state() -> list[dict[str, object]]:
    return [
        {
            "guild_id": "1",
            "guild_name": "Guild",
            "index_status": "active",
            "reason": "",
        }
    ]


def _mark_current_index(
    store: DiscordLifecycleStore,
    *,
    sync_id: str,
    snapshot_id: str,
) -> bool:
    chunks_dir = store.root_dir.parent / "test-index" / snapshot_id / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    chunks_path = chunks_dir / "chunks.jsonl"
    lines: list[str] = []
    for state in store.load_current_manifest().get("channels", []):
        if not isinstance(state, dict):
            continue
        if str(state.get("observed_status") or "") != "active":
            continue
        if int(state.get("message_count") or 0) <= 0:
            continue
        payload = {
            "id": f"{state.get('guild_id')}:{state.get('channel_id')}",
            "metadata": {
                "source_type": "discord_message",
                "guild_id": str(state.get("guild_id") or ""),
                "channel_id": str(state.get("channel_id") or ""),
                "source_channel_revision": str(
                    state.get("source_revision") or ""
                ),
            },
        }
        lines.append(json.dumps(payload, ensure_ascii=False))
    chunks_path.write_text(
        "\n".join(lines) + ("\n" if lines else ""),
        encoding="utf-8",
    )
    return store.mark_index_published(
        sync_id=sync_id,
        snapshot_id=snapshot_id,
        chunks_path=chunks_path,
        chunks_dir=chunks_dir,
    )


class DiscordSourceLifecycleTests(unittest.TestCase):
    def test_legacy_layout_without_lifecycle_pointer_is_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = DiscordLifecycleStore(root_dir=Path(tmp) / "messages")

            self.assertEqual(
                store.channel_status(guild_id="1", channel_id="10"),
                "quarantined",
            )

    def test_collector_reads_complete_history_without_incremental_after_cursor(self) -> None:
        module_name = "kumc_agent.infra.loaders.discord_impl"
        used_fake_discord = False
        try:
            discord_impl = importlib.import_module(module_name)
        except ModuleNotFoundError as exc:
            if exc.name != "discord":
                raise
            used_fake_discord = True
            fake_discord = types.ModuleType("discord")

            class FakeClient:
                def __init__(self, **kwargs: object) -> None:  # noqa: ARG002
                    pass

            class FakeThread:
                pass

            fake_discord.Client = FakeClient  # type: ignore[attr-defined]
            fake_discord.Thread = FakeThread  # type: ignore[attr-defined]
            fake_discord.Forbidden = type(  # type: ignore[attr-defined]
                "Forbidden",
                (Exception,),
                {},
            )
            fake_discord.MessageType = SimpleNamespace(  # type: ignore[attr-defined]
                default="default",
                reply="reply",
            )
            fake_discord.Intents = SimpleNamespace(  # type: ignore[attr-defined]
                default=lambda: SimpleNamespace()
            )
            fake_discord.abc = SimpleNamespace()  # type: ignore[attr-defined]
            sys.modules.pop(module_name, None)
            with patch.dict(sys.modules, {"discord": fake_discord}):
                discord_impl = importlib.import_module(module_name)

        FetchStats = discord_impl.FetchStats
        DiscordMessageCollector = discord_impl._DiscordMessageCollector
        captured_history_kwargs: dict[str, object] = {}

        class FakeChannel:
            id = 10
            name = "general"
            category = None
            parent_id = None
            type = "text"

            @staticmethod
            def permissions_for(member: object) -> object:  # noqa: ARG004
                return SimpleNamespace(
                    view_channel=True,
                    read_message_history=True,
                    value=3,
                )

            @staticmethod
            def history(**kwargs: object):
                captured_history_kwargs.update(kwargs)

                async def _messages():
                    yield SimpleNamespace(
                        id=1,
                        author=SimpleNamespace(
                            id=100,
                            bot=False,
                            display_name="member",
                            name="member",
                        ),
                        webhook_id=None,
                        is_system=lambda: False,
                        type=None,
                        mentions=[],
                        content="hello",
                        created_at=datetime(2026, 8, 3, tzinfo=timezone.utc),
                        edited_at=None,
                    )

                return _messages()

        guild = SimpleNamespace(id=1, name="Guild")
        with tempfile.TemporaryDirectory() as tmp:
            store = DiscordLifecycleStore(root_dir=Path(tmp) / "messages")
            session = store.begin_sync(source_guild_ids=[1])
            collector = object.__new__(DiscordMessageCollector)
            collector._sync_session = session
            collector._reference_metadata_enabled = False
            collector._stats = FetchStats()
            collector._author_name_map = {}

            asyncio.run(
                collector._collect_channel(
                    guild,
                    FakeChannel(),
                    SimpleNamespace(id=999),
                )
            )

            self.assertEqual(
                captured_history_kwargs,
                {"limit": None, "oldest_first": True},
            )
            staged = session.workspace.active_dir / "1" / "10.jsonl"
            self.assertTrue(staged.exists())
            payload = json.loads(staged.read_text(encoding="utf-8").strip())
            self.assertEqual(payload["metadata"]["message_id"], "1")
            self.assertTrue(payload["metadata"]["source_checksum"])
            self.assertTrue(payload["metadata"]["source_revision"])
            self.assertTrue(payload["metadata"]["source_channel_revision"])
            session.abort()
        if used_fake_discord:
            sys.modules.pop(module_name, None)

    def test_edit_and_delete_replace_raw_and_stay_denied_until_index_publish(self) -> None:
        now = [datetime(2026, 8, 3, tzinfo=timezone.utc)]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "messages"
            store = DiscordLifecycleStore(root_dir=root, clock=lambda: now[0])

            initial = store.begin_sync(source_guild_ids=[1])
            initial.stage_active_channel(
                guild_id=1,
                channel_id=10,
                guild_name="Guild",
                channel_name="general",
                parent_channel_id=None,
                channel_type="text",
                source_acl_hash="acl-v1",
                records=[_record("1", "alpha"), _record("2", "beta")],
            )
            initial_sync_id = initial.finalize(guilds=_guild_state())

            self.assertEqual(
                store.channel_status(guild_id="1", channel_id="10"),
                "quarantined",
            )
            self.assertTrue(
                _mark_current_index(
                    store,
                    sync_id=initial_sync_id,
                    snapshot_id="index-1",
                )
            )
            initial_payload = json.loads(
                (store.resolve_active_dir() / "1" / "10.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()[0]
            )
            initial_revision = str(
                initial_payload["metadata"]["source_channel_revision"]
            )
            self.assertEqual(
                store.channel_status(
                    guild_id="1",
                    channel_id="10",
                    source_revision=initial_revision,
                ),
                "active",
            )
            self.assertEqual(
                store.channel_status(
                    guild_id="1",
                    channel_id="10",
                    source_revision="stale-revision",
                ),
                "quarantined",
            )

            now[0] += timedelta(hours=1)
            update = store.begin_sync(source_guild_ids=[1])
            result = update.stage_active_channel(
                guild_id=1,
                channel_id=10,
                guild_name="Guild",
                channel_name="general",
                parent_channel_id=None,
                channel_type="text",
                source_acl_hash="acl-v1",
                records=[_record("1", "alpha edited", revision="r2")],
            )
            update_sync_id = update.finalize(guilds=_guild_state())

            self.assertTrue(result["changed"])
            self.assertEqual(result["edited"], 1)
            self.assertEqual(result["deleted"], 1)
            self.assertEqual(
                store.channel_status(guild_id="1", channel_id="10"),
                "quarantined",
            )

            active_path = store.resolve_active_dir() / "1" / "10.jsonl"
            active_text = active_path.read_text(encoding="utf-8")
            self.assertIn("alpha edited", active_text)
            self.assertNotIn("beta", active_text)
            updated_payload = json.loads(active_text.splitlines()[0])
            updated_revision = str(
                updated_payload["metadata"]["source_channel_revision"]
            )
            self.assertNotEqual(updated_revision, initial_revision)
            self.assertEqual(
                len([path for path in store.releases_dir.iterdir() if path.is_dir()]),
                1,
            )

            manifest = store.load_current_manifest()
            tombstone = next(
                row
                for row in manifest["tombstones"]
                if row["external_id"] == "discord_message:1:10:2"
            )
            self.assertEqual(tombstone["index_status"], "deleted")
            self.assertNotIn("text", tombstone)

            all_persisted_text = "\n".join(
                path.read_text(encoding="utf-8", errors="ignore")
                for path in root.rglob("*")
                if path.is_file()
            )
            self.assertNotIn('"text":"beta"', all_persisted_text)

            self.assertTrue(
                _mark_current_index(
                    store,
                    sync_id=update_sync_id,
                    snapshot_id="index-2",
                )
            )
            self.assertEqual(
                store.channel_status(
                    guild_id="1",
                    channel_id="10",
                    source_revision=updated_revision,
                ),
                "active",
            )
            self.assertEqual(
                store.channel_status(
                    guild_id="1",
                    channel_id="10",
                    source_revision=initial_revision,
                ),
                "quarantined",
            )

    def test_index_publish_requires_matching_channel_revision_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = DiscordLifecycleStore(root_dir=root / "messages")
            session = store.begin_sync(source_guild_ids=[1])
            session.stage_active_channel(
                guild_id=1,
                channel_id=10,
                guild_name="Guild",
                channel_name="general",
                parent_channel_id=None,
                channel_type="text",
                source_acl_hash="acl",
                records=[_record("1", "current")],
            )
            sync_id = session.finalize(guilds=_guild_state())
            raw_payload = json.loads(
                (store.resolve_active_dir() / "1" / "10.jsonl")
                .read_text(encoding="utf-8")
                .strip()
            )
            revision = str(raw_payload["metadata"]["source_channel_revision"])

            chunks_dir = root / "artifact" / "chunks"
            chunks_dir.mkdir(parents=True)
            chunks_path = chunks_dir / "chunks.jsonl"
            chunks_path.write_text("", encoding="utf-8")
            with self.assertRaisesRegex(
                ValueError,
                "missing from the core index chunks",
            ):
                store.mark_index_published(
                    sync_id=sync_id,
                    snapshot_id="index-missing",
                    chunks_path=chunks_path,
                    chunks_dir=chunks_dir,
                )

            chunk_payload = {
                "id": "chunk-1",
                "metadata": {
                    "source_type": "discord_message",
                    "guild_id": "1",
                    "channel_id": "10",
                    "source_channel_revision": "stale-revision",
                },
            }
            chunks_path.write_text(
                json.dumps(chunk_payload, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "revision mismatch"):
                store.mark_index_published(
                    sync_id=sync_id,
                    snapshot_id="index-stale",
                    chunks_path=chunks_path,
                    chunks_dir=chunks_dir,
                )

            chunk_payload["metadata"]["source_channel_revision"] = revision
            chunks_path.write_text(
                json.dumps(chunk_payload, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            self.assertTrue(
                store.mark_index_published(
                    sync_id=sync_id,
                    snapshot_id="index-current",
                    chunks_path=chunks_path,
                    chunks_dir=chunks_dir,
                )
            )

    def test_unchanged_reconciliation_does_not_quarantine_active_channel(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = DiscordLifecycleStore(root_dir=Path(tmp) / "messages")
            initial = store.begin_sync(source_guild_ids=[1])
            initial.stage_active_channel(
                guild_id=1,
                channel_id=10,
                guild_name="Guild",
                channel_name="general",
                parent_channel_id=None,
                channel_type="text",
                source_acl_hash="acl",
                records=[_record("1", "same")],
            )
            first_sync = initial.finalize(guilds=_guild_state())
            _mark_current_index(
                store,
                sync_id=first_sync,
                snapshot_id="index-1",
            )

            unchanged = store.begin_sync(source_guild_ids=[1])
            result = unchanged.stage_active_channel(
                guild_id=1,
                channel_id=10,
                guild_name="Guild",
                channel_name="general",
                parent_channel_id=None,
                channel_type="text",
                source_acl_hash="acl",
                records=[_record("1", "same")],
            )
            unchanged.finalize(guilds=_guild_state())

            self.assertFalse(result["changed"])
            self.assertEqual(
                store.channel_status(guild_id="1", channel_id="10"),
                "active",
            )

            renamed = store.begin_sync(source_guild_ids=[1])
            renamed_result = renamed.stage_active_channel(
                guild_id=1,
                channel_id=10,
                guild_name="Guild",
                channel_name="renamed",
                parent_channel_id=None,
                channel_type="text",
                source_acl_hash="acl",
                records=[_record("1", "same")],
            )
            renamed.finalize(guilds=_guild_state())
            self.assertTrue(renamed_result["changed"])
            self.assertEqual(
                store.channel_status(guild_id="1", channel_id="10"),
                "quarantined",
            )

    def test_permission_loss_removes_active_raw_and_reactivation_requires_publish(self) -> None:
        now = [datetime(2026, 8, 3, tzinfo=timezone.utc)]
        with tempfile.TemporaryDirectory() as tmp:
            store = DiscordLifecycleStore(
                root_dir=Path(tmp) / "messages",
                clock=lambda: now[0],
            )
            initial = store.begin_sync(source_guild_ids=[1])
            initial.stage_active_channel(
                guild_id=1,
                channel_id=10,
                guild_name="Guild",
                channel_name="private",
                parent_channel_id=None,
                channel_type="text",
                source_acl_hash="acl-readable",
                records=[_record("1", "secret")],
            )
            first_sync = initial.finalize(guilds=_guild_state())
            _mark_current_index(
                store,
                sync_id=first_sync,
                snapshot_id="index-1",
            )

            now[0] += timedelta(hours=1)
            denied = store.begin_sync(source_guild_ids=[1])
            readable_history_revision = store.history_revision()
            denied.stage_inactive_channel(
                guild_id=1,
                channel_id=10,
                status="permission_lost",
                reason="channel_read_permission_lost",
            )
            denied_sync = denied.finalize(guilds=_guild_state())

            self.assertNotEqual(store.history_revision(), readable_history_revision)

            self.assertEqual(
                store.channel_status(guild_id="1", channel_id="10"),
                "permission_lost",
            )
            self.assertFalse((store.resolve_active_dir() / "1" / "10.jsonl").exists())
            _mark_current_index(
                store,
                sync_id=denied_sync,
                snapshot_id="index-2",
            )
            self.assertEqual(
                store.channel_status(guild_id="1", channel_id="10"),
                "permission_lost",
            )

            now[0] += timedelta(hours=1)
            restored = store.begin_sync(source_guild_ids=[1])
            restored.stage_active_channel(
                guild_id=1,
                channel_id=10,
                guild_name="Guild",
                channel_name="private",
                parent_channel_id=None,
                channel_type="text",
                source_acl_hash="acl-readable-again",
                records=[_record("3", "restored")],
            )
            restored_sync = restored.finalize(guilds=_guild_state())
            self.assertEqual(
                store.channel_status(guild_id="1", channel_id="10"),
                "quarantined",
            )
            _mark_current_index(
                store,
                sync_id=restored_sync,
                snapshot_id="index-3",
            )
            self.assertEqual(
                store.channel_status(guild_id="1", channel_id="10"),
                "active",
            )

    def test_tombstones_expire_without_retaining_deleted_content(self) -> None:
        now = [datetime(2026, 8, 3, tzinfo=timezone.utc)]
        with tempfile.TemporaryDirectory() as tmp:
            store = DiscordLifecycleStore(
                root_dir=Path(tmp) / "messages",
                tombstone_retention_days=1,
                clock=lambda: now[0],
            )
            initial = store.begin_sync(source_guild_ids=[1])
            initial.stage_active_channel(
                guild_id=1,
                channel_id=10,
                guild_name="Guild",
                channel_name="general",
                parent_channel_id=None,
                channel_type="text",
                source_acl_hash="acl",
                records=[_record("1", "temporary")],
            )
            sync_id = initial.finalize(guilds=_guild_state())
            _mark_current_index(
                store,
                sync_id=sync_id,
                snapshot_id="index-1",
            )

            denied = store.begin_sync(source_guild_ids=[1])
            denied.stage_inactive_channel(
                guild_id=1,
                channel_id=10,
                status="quarantined",
                reason="channel_history_fetch_failed",
            )
            denied.finalize(guilds=_guild_state())
            self.assertEqual(len(store.load_current_manifest()["tombstones"]), 1)
            self.assertEqual(
                store.channel_status(guild_id="1", channel_id="10"),
                "quarantined",
            )

            now[0] += timedelta(days=2)
            restored = store.begin_sync(source_guild_ids=[1])
            restored.stage_active_channel(
                guild_id=1,
                channel_id=10,
                guild_name="Guild",
                channel_name="general",
                parent_channel_id=None,
                channel_type="text",
                source_acl_hash="acl",
                records=[_record("2", "current")],
            )
            restored.finalize(guilds=_guild_state())
            self.assertEqual(store.load_current_manifest()["tombstones"], [])

    def test_corrupt_lifecycle_manifest_is_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = DiscordLifecycleStore(root_dir=Path(tmp) / "messages")
            session = store.begin_sync(source_guild_ids=[1])
            session.stage_active_channel(
                guild_id=1,
                channel_id=10,
                guild_name="Guild",
                channel_name="general",
                parent_channel_id=None,
                channel_type="text",
                source_acl_hash="acl",
                records=[_record("1", "active")],
            )
            sync_id = session.finalize(guilds=_guild_state())
            _mark_current_index(
                store,
                sync_id=sync_id,
                snapshot_id="index-1",
            )

            manifest_path = store.releases_dir / sync_id / "manifest.json"
            manifest_path.write_text("{}", encoding="utf-8")

            self.assertEqual(
                store.channel_status(guild_id="1", channel_id="10"),
                "quarantined",
            )
            with self.assertRaisesRegex(RuntimeError, "pointer is invalid"):
                store.resolve_active_dir()

    def test_raw_removal_cleans_stale_first_stage_chunks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            chunk_dir = root / "chunks"
            chunk_dir.mkdir(parents=True)
            stale_chunk = chunk_dir / "1__10.jsonl"
            stale_chunk.write_text(
                json.dumps({"text": "stale", "metadata": {}}, ensure_ascii=False)
                + "\n",
                encoding="utf-8",
            )

            cleanup_stale_jsonl_outputs(
                output_dir=chunk_dir,
                expected_names=set(),
            )

            self.assertFalse(stale_chunk.exists())

    def test_stale_chunk_removal_failure_aborts_reconciliation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            chunk_dir = Path(tmp) / "chunks"
            blocked_output = chunk_dir / "blocked.jsonl"
            blocked_output.mkdir(parents=True)

            with self.assertRaisesRegex(
                RuntimeError,
                "Failed to remove stale derived artifacts",
            ):
                cleanup_stale_jsonl_outputs(
                    output_dir=chunk_dir,
                    expected_names=set(),
                )


if __name__ == "__main__":
    unittest.main()
