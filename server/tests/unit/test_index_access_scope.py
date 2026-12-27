from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from kumc_agent.domain.policies.access_scope import access_scope_from_metadata


class IndexAccessScopeTests(unittest.TestCase):
    def test_drive_chunks_are_marked_for_all_allowed_guilds(self) -> None:
        scope = access_scope_from_metadata(
            {},
            source_type="docs",
        )

        self.assertEqual(scope, {"visibility": "allowed_guilds"})

    def test_discord_chunking_derives_scope_for_existing_raw_records(self) -> None:
        scope = access_scope_from_metadata(
            {"guild_id": "1", "channel_id": "10"},
            source_type="discord_message",
        )

        self.assertEqual(
            scope,
            {"visibility": "allowed_guilds", "source_guild_id": "1"},
        )

    def test_public_sources_receive_public_scope(self) -> None:
        scope = access_scope_from_metadata(
            {},
            source_type="hatenablog",
        )

        self.assertEqual(scope, {"visibility": "public"})


if __name__ == "__main__":
    unittest.main()
