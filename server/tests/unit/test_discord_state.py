from __future__ import annotations

import asyncio
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from kumc_agent.domain.models.discord_state import DiscordStateQuery
from kumc_agent.domain.models.retrieval import AccessContext
from kumc_agent.features.indexing.change_detection import build_source_manifest
from kumc_agent.features.rag.access import RagAccessFilter
from kumc_agent.infra.loaders.discord_lifecycle import DiscordLifecycleStore
from kumc_agent.infra.loaders.discord_state_store import read_state_documents, state_chunks
from kumc_agent.infra.storage.discord_state import DiscordStateRepository, write_catalog, validate_catalog


def member(identifier, name=None, roles=("1", "10")):
    return {"id": str(identifier), "username": name or f"user{identifier}",
            "display_name": name or f"member{identifier}", "nick": "", "global_name": "",
            "role_ids": list(roles), "joined_at": "2026-01-01T00:00:00+00:00", "bot": False}


def role(identifier="10", name="幹部"):
    return {"id": identifier, "name": name, "position": 1, "permissions": ["view_channel"], "managed": False}


def channel(identifier="20", name="general", kind="text", parent="22"):
    return {"id": identifier, "name": name, "type": kind, "parent_id": parent,
            "category_id": parent, "category_name": "運営" if parent else "", "position": 0}


def reaction_message(users, *, identifier="30", burst=False):
    reactions = [{"emoji": "👍", "emoji_name": "👍", "emoji_id": "", "type": "normal",
                  "count": len(users), "users": users, "users_complete": True}]
    if burst:
        reactions.append({**reactions[0], "type": "burst", "count": 1, "users": users[:1]})
    return {"id": identifier, "text": "", "author": {"id": "999", "bot": True}, "channel_id": "20",
            "created_at": "2026-11-01T00:00:00+00:00", "reactions": reactions,
            "source_uri": f"https://discord.com/channels/1/20/{identifier}"}


class DiscordStateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.store = DiscordLifecycleStore(root_dir=self.root / "raw" / "messages")
        self.generation = 0
        self.snapshot = SimpleNamespace(index_dir=self.root / "missing")
        self.resolver = SimpleNamespace(pin=lambda: self.snapshot)
        self.repo = DiscordStateRepository(snapshot_resolver=self.resolver, lifecycle=self.store,
                                           source_guild_ids=("1",), question_guild_ids=("2",))
        self.access = AccessContext(user_id="100", guild_id="2")
        self.units = [
            ("roles", "guild", [role(), role("1", "@everyone")]),
            ("members", "guild", [member(i) for i in range(101, 222)]),
            ("channels", "guild", [channel(), channel("21", "voice", "voice"), channel("22", "運営", "category", "")]),
            ("events", "guild", [{"id": "40", "name": "例会", "start_time": "2026-11-07T11:00:00Z",
                                    "status": "scheduled", "users": [member(101)], "interested_count": 1,
                                    "users_complete": True, "source_uri": "https://discord.com/events/1/40"}]),
            ("reactions", "20", [reaction_message([member(i) for i in range(101, 202)], burst=True),
                                   {**reaction_message([], identifier="31"), "reactions": []}]),
        ]

    def collect(self, units=None, *, failed_kind="", complete=True):
        session = self.store.begin_sync(source_guild_ids=[1])
        for kind, scope, rows in self.units if units is None else units:
            session.stage_resource(guild_id="1", guild_name="KUMC", kind=kind, scope_id=scope, rows=rows,
                                   status="quarantined" if kind == failed_kind else "active", complete=complete)
        session.finalize(guilds=[{"guild_id": "1", "index_status": "active"}])
        return session

    def publish(self, session):
        self.generation += 1
        root = self.root / f"generation-{self.generation}"
        chunks_dir = root / "chunks"
        chunks_dir.mkdir(parents=True)
        documents = read_state_documents(self.store.resolve_active_dir())
        write_catalog(root / "index" / "discord_state.sqlite3", documents)
        path = chunks_dir / "chunks.jsonl"
        path.write_text("".join(json.dumps(asdict(chunk), ensure_ascii=False) + "\n" for chunk in state_chunks(documents)), encoding="utf-8")
        self.assertTrue(self.store.mark_index_published(sync_id=session.workspace.sync_id,
                        snapshot_id=str(self.generation), chunks_path=path, chunks_dir=chunks_dir))
        self.snapshot = SimpleNamespace(index_dir=root / "index")
        return documents

    def query(self, **kwargs):
        return self.repo.query([DiscordStateQuery(**kwargs)], access=self.access)

    def payload(self, **kwargs):
        result = self.query(**kwargs)
        self.assertTrue(result.chunks, result.instruction)
        return json.loads(result.chunks[0].text.split("\n", 1)[1])

    def test_exact_member_count_and_pagination_are_independent_of_top_k(self):
        self.publish(self.collect())
        count = self.payload(kind="members", operation="count", role="幹部")
        self.assertEqual(count["total"], 121)
        self.assertEqual(count["rows"], [])
        first = self.payload(kind="members", role="幹部")
        last = self.payload(kind="members", role="幹部", page=3)
        self.assertEqual(len(first["rows"]), 50)
        self.assertTrue(first["has_more"])
        self.assertEqual(len(last["rows"]), 21)
        self.assertEqual(last["range_start"], 101)
        self.assertFalse(last["has_more"])
        self.assertIn("+09:00", first["observed_at_jst"]["from"])

    def test_role_details_and_member_role_lookup(self):
        self.publish(self.collect())
        result = self.payload(kind="roles", operation="detail", target="幹部")
        self.assertEqual(result["relation"], "role_members")
        self.assertEqual(result["total"], 121)
        self.assertEqual(self.payload(kind="roles", member="member101")["total"], 2)
        self.assertEqual(self.payload(kind="roles")["rows"][0]["member_count"], 121)

    def test_category_and_empty_voice_channel_are_searchable(self):
        self.publish(self.collect())
        result = self.payload(kind="channels", channel="運営")
        self.assertEqual({row["type"] for row in result["rows"]}, {"text", "voice"})
        categories = self.payload(kind="channels", channel_type="category")
        self.assertEqual(categories["rows"][0]["name"], "運営")

    def test_event_dates_interest_and_source(self):
        self.publish(self.collect())
        self.assertEqual(self.payload(kind="events", start_date="2026-11-02", end_date="2026-11-09")["total"], 1)
        self.assertEqual(self.payload(kind="events", start_date="2026-11-08", end_date="2026-11-09")["total"], 0)
        result = self.query(kind="events", target="例会", operation="detail")
        payload = json.loads(result.chunks[0].text.split("\n", 1)[1])
        self.assertEqual(payload["relation"], "interested_users")
        self.assertEqual(result.chunks[0].metadata["source_uri"], "https://discord.com/events/1/40")

    def test_reaction_counts_unique_people_and_pages(self):
        self.publish(self.collect())
        result = self.payload(kind="reactions", message="https://discord.com/channels/1/20/30", operation="detail", page=3)
        self.assertEqual(result["reaction_count"], 102)
        self.assertEqual(result["unique_user_count"], 101)
        self.assertEqual(result["total"], 102)
        self.assertEqual(len(result["rows"]), 2)
        self.assertEqual(self.payload(kind="reactions", message="31", operation="detail")["reaction_count"], 0)

    def test_same_count_different_reactors_invalidates_old_snapshot(self):
        self.publish(self.collect())
        original = self.query(kind="reactions", message="30", operation="detail").chunks[0]
        before = self.store.history_revision()
        self.units[-1][2][0]["reactions"][0]["users"][-1] = member(9999)
        session = self.collect()
        self.assertNotEqual(before, self.store.history_revision())
        self.assertFalse(self.query(kind="reactions", message="30").chunks)
        acl = RagAccessFilter(source_guild_ids=("1",), question_guild_ids=("2",), discord_source_status=self.store)
        self.assertFalse(acl.allow_chunk(original, access=self.access))
        self.publish(session)
        result = self.payload(kind="reactions", message="30", operation="detail", member="9999")
        self.assertEqual(result["rows"][0]["user"]["id"], "9999")

    def test_unpublished_new_scope_invalidates_aggregate_totals(self):
        self.publish(self.collect())
        original = self.query(kind="reactions", operation="count").chunks[0]
        self.units.append(("reactions", "21", [reaction_message([member(101)], identifier="32")]))
        session = self.collect()
        acl = RagAccessFilter(source_guild_ids=("1",), question_guild_ids=("2",), discord_source_status=self.store)
        self.assertFalse(acl.allow_chunk(original, access=self.access))
        pending = self.payload(kind="reactions", operation="count")
        self.assertFalse(pending["complete"])
        self.assertIsNone(pending["total"])
        self.publish(session)
        self.assertEqual(self.payload(kind="reactions", operation="count")["total"], 2)

    def test_member_departure_and_role_change_replace_prior_state(self):
        self.publish(self.collect())
        self.units[1][2].pop()
        self.units[1][2][0]["role_ids"] = ["1"]
        self.publish(self.collect())
        self.assertEqual(self.payload(kind="members", operation="count", role="幹部")["total"], 119)

    def test_failed_member_collection_is_not_zero(self):
        self.publish(self.collect())
        self.publish(self.collect(failed_kind="members"))
        result = self.query(kind="members", operation="count")
        self.assertFalse(result.chunks)
        self.assertIn("取得失敗", result.instruction)
        roles = self.payload(kind="roles")
        self.assertEqual(len(roles["rows"]), 2)
        self.assertTrue(all(row["member_count"] is None for row in roles["rows"]))

    def test_partial_channel_inventory_is_not_complete(self):
        self.publish(self.collect(complete=False))
        result = self.payload(kind="channels", operation="count")
        self.assertFalse(result["complete"])
        self.assertIsNone(result["total"])
        self.assertEqual(result["known_count"], 3)

    def test_disappearing_reaction_scope_is_unknown_not_an_empty_collection(self):
        self.units.append(("reactions", "21", [reaction_message([member(101)], identifier="32")]))
        self.publish(self.collect())
        self.units = [unit for unit in self.units if unit[:2] != ("reactions", "20")]
        session = self.collect()
        unavailable = session.resources["1:reactions:20"]
        self.assertEqual(unavailable["status"], "quarantined")
        self.assertEqual(unavailable["record_count"], 0)
        self.publish(session)
        result = self.payload(kind="reactions", operation="count")
        self.assertFalse(result["complete"])
        self.assertIsNone(result["total"])
        self.assertEqual(result["known_count"], 1)

    def test_partial_reaction_users_do_not_claim_unique_total(self):
        self.units[-1][2][0]["reactions"][0]["users_complete"] = False
        self.units[-1][2][0]["reactions"][0]["users"] = []
        self.publish(self.collect())
        result = self.payload(kind="reactions", message="30", operation="detail")
        self.assertFalse(result["complete"])
        self.assertIsNone(result["unique_user_count"])

    def test_no_change_sync_keeps_fingerprint_and_refreshes_observation(self):
        old_docs = self.publish(self.collect())
        session = self.collect()
        new_docs = read_state_documents(self.store.resolve_active_dir())
        old = build_source_manifest(documents=old_docs, config_payload={"test": True})
        new = build_source_manifest(documents=new_docs, config_payload={"test": True})
        self.assertEqual(old.fingerprint, new.fingerprint)
        self.assertTrue(self.query(kind="members").chunks)
        self.assertTrue(all(not row["pending_index_publish"] for row in self.store.load_current_manifest()["resources"]))

    def test_snapshot_missing_and_source_removed_are_fail_closed(self):
        self.assertIn("未収集", self.query(kind="events").instruction)
        self.publish(self.collect())
        self.store.publish_all_inactive(source_guild_ids=(), status="permission_lost", reason="removed")
        self.assertFalse(self.query(kind="events").chunks)

    def test_ambiguous_names_request_disambiguation(self):
        self.units[0][2].append(role("11", "幹部"))
        self.publish(self.collect())
        result = self.payload(kind="members", role="幹部")
        self.assertEqual(result["status"], "ambiguous")
        self.assertEqual(len(result["candidates"]), 2)

    def test_outside_source_and_question_allowlists_is_denied(self):
        self.publish(self.collect())
        self.assertFalse(self.query(kind="reactions", message="https://discord.com/channels/999/20/30").chunks)
        result = self.repo.query([DiscordStateQuery(kind="members")], access=AccessContext(guild_id="999"))
        self.assertFalse(result.chunks)
        self.assertIn("権限", result.instruction)

    def test_catalog_tampering_prevents_validation_and_publish(self):
        self.publish(self.collect())
        path = self.snapshot.index_dir / "discord_state.sqlite3"
        with sqlite3.connect(path) as db:
            db.execute("DELETE FROM records WHERE entity_id='101' AND kind='members'")
        with self.assertRaises(ValueError):
            validate_catalog(path)

    def test_query_schema_rejects_invalid_values(self):
        for value in ({"kind": "unknown"}, {"kind": "events", "page": 0}, {"kind": "members", "bot": "guess"}):
            with self.assertRaises(ValueError):
                DiscordStateQuery.from_mapping(value)

    def test_event_url_and_profile_url_resolve(self):
        self.publish(self.collect())
        event = self.payload(kind="events", target="https://discord.com/events/1/40", operation="detail")
        self.assertEqual(event["entity"]["id"], "40")
        self.assertEqual(self.payload(kind="members", target="https://discord.com/users/101")["total"], 1)

    def test_person_filtered_reaction_count_and_message_source(self):
        self.publish(self.collect())
        result = self.payload(kind="reactions", message="30", member="101", operation="count")
        self.assertEqual(result["reaction_count"], 2)
        self.assertEqual(result["unique_user_count"], 1)
        chunk = self.query(kind="reactions", message="30").chunks[0]
        self.assertEqual(chunk.metadata["source_uri"], "https://discord.com/channels/1/20/30")

    def test_emoji_filter_does_not_list_nonmatching_messages(self):
        self.publish(self.collect())
        self.assertEqual(self.payload(kind="reactions", emoji="❌")["total"], 0)

    def test_publish_with_previous_catalog_rejects_new_source_revision(self):
        self.publish(self.collect())
        self.units[1][2].pop()
        session = self.collect()
        root = self.snapshot.index_dir.parent
        with self.assertRaises(ValueError):
            self.store.mark_index_published(sync_id=session.workspace.sync_id, snapshot_id="bad",
                                            chunks_path=root / "chunks" / "chunks.jsonl", chunks_dir=root / "chunks")
        self.assertFalse(self.query(kind="members").chunks)
        self.assertTrue(self.query(kind="events").chunks)

    def test_structured_results_reach_common_answer_path_in_all_modes(self):
        from kumc_agent.domain.models.answer import Answer
        from kumc_agent.domain.models.routing import RoutingDecision
        from kumc_agent.features.rag.config import RagConfig, RagGenerationSettings
        from kumc_agent.features.rag.service import RagService
        from kumc_agent.usecases.chat.answer import ChatAnswerUsecase, ChatRequest
        self.publish(self.collect())
        generation_config = RagGenerationSettings(provider="test", temperature=0, max_output_tokens=128, prompt_name="test")
        config = RagConfig(top_k=1, dense_top_k=1, sparse_top_k=0, sparse_initial_sparse_top_k=0,
                           rerank_pool_size=1, mmr_lambda=1, recency_weight_soft=0, recency_weight_hard=0,
                           recency_half_life_days=30, source_max_count=3, recency_mode="off",
                           rag_generation=generation_config, no_rag_generation=generation_config,
                           refusal_generation=generation_config, parent_doc_enabled=False, mmr_enabled=False,
                           source_guild_ids=("1",), question_guild_ids=("2",), context_max_characters=20)
        for fast, heavy in ((False, False), (True, False), (False, True)):
            with self.subTest(fast=fast, heavy=heavy):
                router = SimpleNamespace(route=Mock(return_value=RoutingDecision(target_model="rag", discord_queries=[
                    DiscordStateQuery(kind="members", operation="count", role="幹部")
                ])))
                generation = SimpleNamespace(generate_rag_answer=Mock(return_value=Answer(text="121人", route="rag")))
                retrieval = SimpleNamespace(retrieve=lambda *args, **kwargs: [], index_dir=self.snapshot.index_dir)
                service = RagService(config=config, router=router, retrieval=retrieval, generation=generation,
                                     reranker=None, discord_source_status=self.store, discord_state=self.repo)
                result = ChatAnswerUsecase(rag_service=service).execute(ChatRequest(
                    query="幹部の人数", access_context=self.access, force_fast_mode=fast,
                    force_heavy_mode=heavy, disable_history=True))
                self.assertIn("121人", result.text)
                router.route.assert_called_once()
                kwargs = generation.generate_rag_answer.call_args.kwargs
                self.assertEqual(kwargs["force_heavy_mode"], heavy)
                self.assertTrue(kwargs["chunks"][0].metadata["discord_state_exact"])
                self.assertIn('"total":121', kwargs["chunks"][0].text)

    def test_query_uses_pinned_catalog_and_cannot_mix_new_generation(self):
        from kumc_agent.features.indexing.paths import IndexSnapshot, IndexSnapshotResolver
        def snapshot(index_dir, identity):
            root = index_dir.parent
            return IndexSnapshot(snapshot_id=identity, release_dir=root, index_dir=index_dir,
                                 chunks_dir=root / "chunks", chunks_path=root / "chunks" / "chunks.jsonl",
                                 documents_path=root / "documents.jsonl", manifest_path=None, manifest_sha256="")
        self.publish(self.collect())
        old = snapshot(self.snapshot.index_dir, "old")
        self.units[1][2].pop()
        self.publish(self.collect())
        current = snapshot(self.snapshot.index_dir, "new")
        resolver = IndexSnapshotResolver(index_root=self.root / "index")
        resolver.resolve = lambda: current
        self.repo.resolver = resolver
        with resolver.pinned_snapshot(old):
            self.assertFalse(self.query(kind="members", operation="count").chunks)
        self.assertEqual(self.payload(kind="members", operation="count")["total"], 120)

    def test_unknown_message_is_not_zero_reactions(self):
        self.publish(self.collect())
        result = self.payload(kind="reactions", message="9999", operation="detail")
        self.assertEqual(result["status"], "not_found")
        self.assertNotIn("reaction_count", result)

    def test_member_filter_with_unavailable_reactors_is_incomplete(self):
        self.units[-1][2][0]["reactions"][0]["users_complete"] = False
        self.units[-1][2][0]["reactions"][0]["users"] = []
        self.publish(self.collect())
        result = self.payload(kind="reactions", message="30", member="9999", operation="count")
        self.assertFalse(result["complete"])
        self.assertIsNone(result["total"])

    def test_departed_reactor_name_works_without_member_directory(self):
        self.units[-1][2][0]["reactions"][0]["users"][-1] = member(9999, "departed")
        self.publish(self.collect(failed_kind="members"))
        result = self.payload(kind="reactions", message="30", member="departed", operation="detail")
        self.assertEqual(result["reaction_count"], 1)
        self.assertTrue(result["complete"])
        self.assertEqual(result["rows"][0]["user"]["id"], "9999")


class DiscordStateCollectorTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        try:
            from kumc_agent.infra.loaders.discord_state_collector import DiscordStateCollector
        except ImportError:
            self.skipTest("discord.py is required for collector adapter tests")
        self.collector = DiscordStateCollector(client=SimpleNamespace(http=SimpleNamespace()), session=None)
        self.guild = SimpleNamespace(id=1, name="KUMC")

    async def test_members_fetch_all_pages_and_keep_non_speakers(self):
        rows = [{"user": {"id": str(i), "username": f"user{i}"}, "roles": ["10"], "joined_at": None} for i in range(1, 1206)]
        fetch = AsyncMock(side_effect=[rows[:1000], rows[1000:]])
        self.collector.client.http.get_members = fetch
        members = await self.collector._members(self.guild, None)
        self.assertEqual(len(members), 1205)
        self.assertEqual(members[-1]["role_ids"], ["1", "10"])
        self.assertEqual(fetch.call_args_list[1].args, (1, 1000, 1000))

    async def test_pagination_error_does_not_return_partial_members(self):
        rows = [{"user": {"id": str(i), "username": "name"}} for i in range(1, 1001)]
        self.collector.client.http.get_members = AsyncMock(side_effect=[rows, RuntimeError("failed")])
        with self.assertRaises(RuntimeError):
            await self.collector._members(self.guild, None)

    async def test_event_users_and_recurrence_are_preserved(self):
        event = {"id": "40", "name": "例会", "status": 1, "scheduled_start_time": "2026-11-07T11:00:00Z",
                 "user_count": 101, "recurrence_rule": {"frequency": 2, "interval": 1}}
        users = [{"user": {"id": str(i), "username": f"user{i}"}} for i in range(1, 102)]
        self.collector.client.http.get_scheduled_events = AsyncMock(return_value=[event])
        self.collector.client.http.get_scheduled_event_users = AsyncMock(side_effect=[users[:100], users[100:]])
        rows = await self.collector._events(self.guild, None)
        self.assertEqual(len(rows[0]["users"]), 101)
        self.assertTrue(rows[0]["users_complete"])
        self.assertEqual(rows[0]["recurrence_rule"], event["recurrence_rule"])

    async def test_reactions_on_empty_bot_post_include_super_reactions(self):
        from discord import ReactionType
        calls = []
        async def users(**kwargs):
            calls.append(kwargs)
            for i in range(101 if kwargs["type"] == ReactionType.normal else 1):
                yield SimpleNamespace(id=i + 1, name=f"user{i}", display_name=f"User {i}", bot=False)
        reaction = SimpleNamespace(emoji="👍", normal_count=101, burst_count=1, users=users)
        message = SimpleNamespace(id=30, content="", author=SimpleNamespace(id=999, name="bot", bot=True),
                                  guild=self.guild, channel=SimpleNamespace(id=20, name="general"), reactions=[reaction],
                                  created_at=datetime.now(timezone.utc), attachments=[SimpleNamespace(filename="image.png")], embeds=[])
        row = await self.collector.message_reactions(message)
        self.assertTrue(row["author"]["bot"])
        self.assertEqual([r["count"] for r in row["reactions"]], [101, 1])
        self.assertEqual(len(row["reactions"][0]["users"]), 101)
        self.assertTrue(all(call["limit"] > 1000 for call in calls))

    async def test_message_collector_observes_bot_reactions_before_text_exclusion(self):
        from kumc_agent.infra.loaders.discord_impl import _DiscordMessageCollector, FetchStats
        from kumc_agent.infra.loaders.discord_state_collector import DiscordStateCollector
        with tempfile.TemporaryDirectory() as tmp:
            store = DiscordLifecycleStore(root_dir=Path(tmp) / "messages")
            session = store.begin_sync(source_guild_ids=[1])
            perms = SimpleNamespace(view_channel=True, read_message_history=True, value=1)
            channel_object = SimpleNamespace(id=20, name="voice", type="voice", category=None,
                                             permissions_for=lambda _: perms)
            message = SimpleNamespace(id=30, content="", guild=self.guild, channel=channel_object,
                                      author=SimpleNamespace(id=999, bot=True, name="bot"), reactions=[],
                                      attachments=[], embeds=[], created_at=datetime.now(timezone.utc))
            async def history(**kwargs):
                yield message
            channel_object.history = history
            collector = _DiscordMessageCollector.__new__(_DiscordMessageCollector)
            collector._sync_session = session
            collector._stats = FetchStats()
            collector._state_collector = DiscordStateCollector(client=collector, session=session)
            await collector._collect_channel(self.guild, channel_object, SimpleNamespace(id=1))
            session.finalize(guilds=[{"guild_id": "1", "index_status": "active"}])
            self.assertEqual(collector.stats.messages, 0)
            documents = read_state_documents(store.resolve_active_dir())
            rows = [doc.metadata["state_data"] for doc in documents if doc.metadata["state_data"]["id"] != "@collection"]
            self.assertEqual(rows[0]["id"], "30")
            self.assertTrue(rows[0]["author"]["bot"])

    async def test_member_failure_does_not_prevent_other_collections(self):
        self.collector.session = SimpleNamespace(stage_resource=Mock())
        self.collector._members = AsyncMock(side_effect=RuntimeError("permission"))
        self.collector._roles = AsyncMock(return_value=[role()])
        self.collector._events = AsyncMock(return_value=[])
        self.guild.fetch_channels = AsyncMock(return_value=[])
        await self.collector.collect_guild(self.guild, None)
        self.collector.finish_channels(self.guild)
        units = {call.kwargs["kind"]: call.kwargs for call in self.collector.session.stage_resource.call_args_list}
        self.assertEqual(units["members"]["status"], "quarantined")
        self.assertEqual(units["roles"]["status"], "active")
        self.assertEqual(units["events"]["status"], "active")
        self.assertEqual(units["channels"]["status"], "active")

    async def test_private_archives_use_joined_endpoint_without_manage_threads(self):
        from kumc_agent.infra.loaders.discord_impl import _DiscordMessageCollector
        for manage_threads in (False, True):
            with self.subTest(manage_threads=manage_threads):
                perms = SimpleNamespace(view_channel=True, read_message_history=True, manage_threads=manage_threads)
                public = SimpleNamespace(id=21, permissions_for=lambda _: perms)
                private = SimpleNamespace(id=22, permissions_for=lambda _: perms)
                calls = []
                async def archives(**kwargs):
                    calls.append(kwargs)
                    yield private if kwargs["private"] else public
                parent = SimpleNamespace(id=20, threads=[], archived_threads=archives, permissions_for=lambda _: perms)
                collector = _DiscordMessageCollector.__new__(_DiscordMessageCollector)
                collector._sync_session = SimpleNamespace(previous_channels={})
                collector._state_collector = Mock()
                collector._collect_channel = AsyncMock()
                seen = set()
                await collector._collect_threads(self.guild, parent, None, seen, include_private_archives=True)
                self.assertEqual(seen, {21, 22})
                self.assertEqual(calls, [{"limit": None, "private": False},
                                         {"limit": None, "private": True, "joined": not manage_threads}])
                self.assertEqual(collector._collect_channel.await_count, 2)
                collector._state_collector.incomplete_channels.assert_not_called()

    async def test_lost_manage_threads_permission_retains_joined_archives_as_partial(self):
        import discord
        from kumc_agent.infra.loaders.discord_impl import _DiscordMessageCollector
        perms = SimpleNamespace(view_channel=True, read_message_history=True, manage_threads=True)
        thread = SimpleNamespace(id=22, permissions_for=lambda _: perms)
        async def archives(**kwargs):
            if kwargs.get("private") and not kwargs.get("joined"):
                raise discord.Forbidden(SimpleNamespace(status=403, reason="Forbidden"), "Missing permission")
            if kwargs.get("joined"):
                yield thread
        parent = SimpleNamespace(id=20, threads=[], archived_threads=archives, permissions_for=lambda _: perms)
        collector = _DiscordMessageCollector.__new__(_DiscordMessageCollector)
        collector._sync_session = SimpleNamespace(previous_channels={})
        collector._state_collector = Mock()
        collector._collect_channel = AsyncMock()
        seen = set()
        await collector._collect_threads(self.guild, parent, None, seen, include_private_archives=True)
        self.assertEqual(seen, {22})
        collector._collect_channel.assert_awaited_once_with(self.guild, thread, None)
        collector._state_collector.incomplete_channels.assert_called_once_with(self.guild)

    async def test_gateway_ready_reconnect_does_not_start_two_syncs(self):
        from kumc_agent.infra.loaders.discord_impl import _DiscordMessageCollector
        collector = _DiscordMessageCollector.__new__(_DiscordMessageCollector)
        started, finish = asyncio.Event(), asyncio.Event()
        async def collect():
            started.set()
            await finish.wait()
        collector._collect = AsyncMock(side_effect=collect)
        collector.close = AsyncMock()
        first = asyncio.create_task(collector.on_ready())
        await started.wait()
        await collector.on_ready()
        finish.set()
        await first
        collector._collect.assert_awaited_once()
        collector.close.assert_awaited_once()


if __name__ == "__main__":
    unittest.main()
