from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml

from tests.integration import test_chat_index_eval as integration_fixtures
from kumc_agent.domain.models.discord_state import DiscordStateQuery
from kumc_agent.domain.models.retrieval import AccessContext
from kumc_agent.domain.models.routing import RoutingDecision
from kumc_agent.infra.loaders.discord_lifecycle import DiscordLifecycleStore
from kumc_agent.runtime.container import build_runtime_context
from kumc_agent.usecases.chat.answer import ChatRequest
from kumc_agent.usecases.indexing.build import BuildIndexRequest
from kumc_agent.usecases.indexing.update import UpdateIndexRequest


class DiscordStateIndexIntegrationTests(unittest.TestCase):
    def test_build_query_no_change_update_and_membership_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            integration_fixtures.ChatIndexEvalIntegrationTests()._write_minimal_project(base)
            config_path = base / "configs" / "ops" / "app.yaml"
            config = yaml.safe_load(config_path.read_text())
            config["integrations"]["discord"].update(server_state_enabled=True, source_guild_allow_list=[1])
            config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
            store = DiscordLifecycleStore(root_dir=base / "data" / "raw" / "messages")

            def collect(member_ids):
                session = store.begin_sync(source_guild_ids=[1])
                for kind, rows in (
                    ("roles", [{"id": "10", "name": "幹部", "position": 1}]),
                    ("members", [{"id": str(i), "display_name": f"user{i}", "role_ids": ["10"], "bot": False} for i in member_ids]),
                ):
                    session.stage_resource(guild_id="1", guild_name="KUMC", kind=kind, rows=rows)
                session.finalize(guilds=[{"guild_id": "1", "index_status": "active"}])

            collect([101, 102, 103])
            with patch.dict(os.environ, {"KUMC_DISABLE_FAISS_RUNTIME": "1", "KUMC_DISCORD_BOT_TOKEN": "dummy",
                                         "KUMC_GEMINI_API_KEY": "dummy", "KUMC_DRIVE_FOLDER_ID": "dummy"}, clear=True), patch(
                "kumc_agent.infra.embeddings.local._load_sentence_transformer", return_value=integration_fixtures._FixtureEncoder()
            ), patch("kumc_agent.infra.llm.llama_cpp.LlamaCppLLM.generate",
                     return_value='{"answer":"収集時点では3人です。","sources":["1"]}'), patch(
                "kumc_agent.features.rag.components.routing.QueryRouter.route",
                return_value=RoutingDecision(target_model="rag", discord_queries=[
                    DiscordStateQuery(kind="members", operation="count", role="幹部")])
            ):
                context = build_runtime_context(base_dir=base)
                self.addCleanup(context.close)
                built = context.build_index.execute(BuildIndexRequest(refresh_sources=False, full_rebuild=True))
                self.assertTrue(built.published)
                self.assertTrue((built.index_dir / "discord_state.sqlite3").is_file())
                answer = context.chat_answer.execute(ChatRequest(query="幹部は何人ですか", access_context=AccessContext.trusted_local()))
                exact = [text for text in answer.metadata["contexts"] if text.startswith("Discord構造化照会")]
                self.assertEqual(json.loads(exact[0].split("\n", 1)[1])["total"], 3)
                self.assertTrue(answer.sources)

                collect([101, 102, 103])
                unchanged = context.update_index.execute(UpdateIndexRequest(refresh_sources=False))
                self.assertEqual(unchanged.status, "skipped")
                self.assertEqual(unchanged.snapshot_id, built.snapshot_id)

                collect([101, 103])
                updated = context.update_index.execute(UpdateIndexRequest(refresh_sources=False))
                self.assertTrue(updated.published)
                self.assertNotEqual(updated.snapshot_id, built.snapshot_id)
                answer = context.chat_answer.execute(ChatRequest(query="幹部は何人ですか", access_context=AccessContext.trusted_local()))
                exact = [text for text in answer.metadata["contexts"] if text.startswith("Discord構造化照会")]
                self.assertEqual(json.loads(exact[0].split("\n", 1)[1])["total"], 2)


if __name__ == "__main__":
    unittest.main()
