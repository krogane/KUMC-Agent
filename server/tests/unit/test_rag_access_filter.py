from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from kumc_agent.domain.models.chunk import Chunk
from kumc_agent.domain.models.retrieval import AccessContext
from kumc_agent.features.rag.access import RagAccessFilter


def _chunk(
    *,
    source_type: str,
    access_scope: dict[str, object] | None,
    channel_id: str = "",
    source_channel_revision: str = "",
) -> Chunk:
    metadata: dict[str, object] = {
        "source_type": source_type,
        "channel_id": channel_id,
        "source_channel_revision": source_channel_revision,
    }
    if access_scope is not None:
        metadata["access_scope"] = access_scope
    return Chunk(
        id=f"{source_type}:{channel_id or 'source'}",
        document_id="doc",
        text="context",
        index=0,
        metadata=metadata,
    )


class RagAccessFilterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.access_filter = RagAccessFilter(
            source_guild_ids=("guild-1", "guild-2"),
            question_guild_ids=("guild-1",),
        )
        self.member = AccessContext(
            user_id="user-1",
            guild_id="guild-1",
            channel_id="channel-current",
            role_ids=("role-1",),
        )

    def test_all_drive_documents_are_available_in_an_allowed_guild(self) -> None:
        drive = _chunk(
            source_type="docs",
            access_scope={"visibility": "allowed_guilds"},
        )

        self.assertTrue(self.access_filter.allow_chunk(drive, access=self.member))

    def test_discord_search_crosses_channels_within_the_same_guild(self) -> None:
        other_channel = _chunk(
            source_type="discord_message",
            access_scope={
                "visibility": "allowed_guilds",
                "source_guild_id": "guild-1",
            },
            channel_id="channel-private-or-other",
        )

        self.assertTrue(
            self.access_filter.allow_chunk(other_channel, access=self.member)
        )

    def test_discord_search_crosses_source_guilds_from_an_allowed_guild(self) -> None:
        other_guild = _chunk(
            source_type="discord_message",
            access_scope={
                "visibility": "allowed_guilds",
                "source_guild_id": "guild-2",
            },
        )

        self.assertTrue(self.access_filter.allow_chunk(other_guild, access=self.member))

    def test_discord_source_outside_source_allowlist_is_denied(self) -> None:
        excluded_source = _chunk(
            source_type="discord_message",
            access_scope={
                "visibility": "allowed_guilds",
                "source_guild_id": "guild-excluded",
            },
        )

        self.assertFalse(
            self.access_filter.allow_chunk(excluded_source, access=self.member)
        )

    def test_empty_source_allowlist_denies_discord_content(self) -> None:
        discord_chunk = _chunk(
            source_type="discord_message",
            access_scope={
                "visibility": "allowed_guilds",
                "source_guild_id": "guild-1",
            },
        )
        access_filter = RagAccessFilter(question_guild_ids=("guild-1",))

        self.assertFalse(access_filter.allow_chunk(discord_chunk, access=self.member))

    def test_non_admin_dm_and_empty_question_allowlist_are_fail_closed(self) -> None:
        drive = _chunk(
            source_type="docs",
            access_scope={"visibility": "allowed_guilds"},
        )
        dm = AccessContext(user_id="user-1")

        self.assertFalse(self.access_filter.allow_chunk(drive, access=dm))
        self.assertFalse(
            RagAccessFilter().allow_chunk(drive, access=self.member)
        )

    def test_missing_scope_is_denied_for_protected_sources_but_public_survives(self) -> None:
        protected = _chunk(source_type="docs", access_scope=None)
        public = _chunk(source_type="hatenablog", access_scope=None)
        unknown = _chunk(source_type="future_connector", access_scope=None)

        self.assertFalse(self.access_filter.allow_chunk(protected, access=self.member))
        self.assertTrue(self.access_filter.allow_chunk(public, access=self.member))
        self.assertFalse(self.access_filter.allow_chunk(unknown, access=self.member))

    def test_scope_cannot_reclassify_a_protected_source_or_omit_provenance(self) -> None:
        public_drive = _chunk(
            source_type="docs",
            access_scope={"visibility": "public"},
        )
        discord_without_source_guild = _chunk(
            source_type="discord_message",
            access_scope={"visibility": "allowed_guilds"},
        )

        self.assertFalse(
            self.access_filter.allow_chunk(public_drive, access=self.member)
        )
        self.assertFalse(
            self.access_filter.allow_chunk(
                discord_without_source_guild,
                access=self.member,
            )
        )

    def test_admin_can_cross_guild_only_when_scope_exists(self) -> None:
        admin = AccessContext(user_id="admin", is_admin=True)
        scoped = _chunk(
            source_type="discord_message",
            access_scope={
                "visibility": "allowed_guilds",
                "source_guild_id": "guild-2",
            },
        )
        missing_scope = _chunk(source_type="discord_message", access_scope=None)

        self.assertTrue(self.access_filter.allow_chunk(scoped, access=admin))
        self.assertFalse(self.access_filter.allow_chunk(missing_scope, access=admin))

    def test_admin_cannot_override_source_allowlist(self) -> None:
        admin = AccessContext(user_id="admin", is_admin=True)
        excluded_source = _chunk(
            source_type="discord_message",
            access_scope={
                "visibility": "allowed_guilds",
                "source_guild_id": "guild-excluded",
            },
        )

        self.assertFalse(
            self.access_filter.allow_chunk(excluded_source, access=admin)
        )

    def test_incomplete_scope_is_denied_even_to_admin(self) -> None:
        admin = AccessContext(user_id="admin", is_admin=True)
        missing_visibility = _chunk(
            source_type="docs",
            access_scope={},
        )
        missing_source_guild = _chunk(
            source_type="discord_message",
            access_scope={"visibility": "allowed_guilds"},
        )

        self.assertFalse(
            self.access_filter.allow_chunk(missing_visibility, access=admin)
        )
        self.assertFalse(
            self.access_filter.allow_chunk(missing_source_guild, access=admin)
        )

    def test_deleted_or_explicitly_denied_chunks_are_denied_even_to_admin(self) -> None:
        admin = AccessContext(user_id="admin", is_admin=True)
        chunk = _chunk(
            source_type="docs",
            access_scope={"visibility": "allowed_guilds"},
        )
        chunk.metadata["index_status"] = "permission_lost"

        self.assertFalse(self.access_filter.allow_chunk(chunk, access=admin))

    def test_discord_lifecycle_denies_pending_or_inactive_channels(self) -> None:
        class StatusReader:
            def __init__(self, status: str) -> None:
                self.status = status

            def channel_status(
                self,
                *,
                guild_id: str,
                channel_id: str,
                source_revision: str | None = None,
            ) -> str:
                self.last_key = (guild_id, channel_id, source_revision)
                return self.status

        chunk = _chunk(
            source_type="discord_message",
            access_scope={
                "visibility": "allowed_guilds",
                "source_guild_id": "guild-1",
            },
            channel_id="channel-10",
            source_channel_revision="revision-2",
        )
        reader = StatusReader("quarantined")
        access_filter = RagAccessFilter(
            source_guild_ids=("guild-1",),
            question_guild_ids=("guild-1",),
            discord_source_status=reader,
        )

        self.assertFalse(access_filter.allow_chunk(chunk, access=self.member))
        self.assertEqual(
            reader.last_key,
            ("guild-1", "channel-10", "revision-2"),
        )
        reader.status = "active"
        self.assertTrue(access_filter.allow_chunk(chunk, access=self.member))

    def test_discord_lifecycle_reader_failure_is_fail_closed(self) -> None:
        class BrokenStatusReader:
            @staticmethod
            def channel_status(
                *,
                guild_id: str,
                channel_id: str,
                source_revision: str | None = None,
            ) -> str:  # noqa: ARG004
                raise RuntimeError("broken lifecycle pointer")

        chunk = _chunk(
            source_type="discord_message",
            access_scope={
                "visibility": "allowed_guilds",
                "source_guild_id": "guild-1",
            },
            channel_id="channel-10",
        )
        access_filter = RagAccessFilter(
            source_guild_ids=("guild-1",),
            question_guild_ids=("guild-1",),
            discord_source_status=BrokenStatusReader(),
        )

        self.assertFalse(access_filter.allow_chunk(chunk, access=self.member))


if __name__ == "__main__":
    unittest.main()
