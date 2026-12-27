from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from kumc_agent.frontends.discord.app import (
    build_discord_access_context,
    is_discord_chat_access_allowed,
)


class DiscordAccessContextTests(unittest.TestCase):
    def test_thread_context_preserves_parent_channel_roles_and_identity(self) -> None:
        message = SimpleNamespace(
            author=SimpleNamespace(
                id=42,
                roles=[SimpleNamespace(id=100), SimpleNamespace(id=200)],
            ),
            guild=SimpleNamespace(id=1),
            channel=SimpleNamespace(id=11, parent_id=10),
        )

        access = build_discord_access_context(message, admin_user_ids=[42])

        self.assertEqual(access.user_id, "42")
        self.assertEqual(access.guild_id, "1")
        self.assertEqual(access.channel_id, "10")
        self.assertEqual(access.thread_id, "11")
        self.assertEqual(access.role_ids, ("100", "200"))
        self.assertTrue(access.is_admin)

    def test_allowed_origin_accepts_every_channel_but_unallowed_origin_and_dm_fail(
        self,
    ) -> None:
        first_channel = build_discord_access_context(
            SimpleNamespace(
                author=SimpleNamespace(id=7, roles=[]),
                guild=SimpleNamespace(id=1),
                channel=SimpleNamespace(id=10, parent_id=None),
            ),
            admin_user_ids=[],
        )
        other_channel = build_discord_access_context(
            SimpleNamespace(
                author=SimpleNamespace(id=7, roles=[]),
                guild=SimpleNamespace(id=1),
                channel=SimpleNamespace(id=999, parent_id=None),
            ),
            admin_user_ids=[],
        )
        other_guild = build_discord_access_context(
            SimpleNamespace(
                author=SimpleNamespace(id=7, roles=[]),
                guild=SimpleNamespace(id=2),
                channel=SimpleNamespace(id=10, parent_id=None),
            ),
            admin_user_ids=[],
        )
        dm = build_discord_access_context(
            SimpleNamespace(
                author=SimpleNamespace(id=7, roles=[]),
                guild=None,
                channel=SimpleNamespace(id=50, parent_id=None),
            ),
            admin_user_ids=[],
        )

        self.assertTrue(
            is_discord_chat_access_allowed(first_channel, question_guild_ids=[1])
        )
        self.assertTrue(
            is_discord_chat_access_allowed(other_channel, question_guild_ids=[1])
        )
        self.assertFalse(
            is_discord_chat_access_allowed(other_guild, question_guild_ids=[1])
        )
        self.assertFalse(is_discord_chat_access_allowed(dm, question_guild_ids=[1]))

    def test_admin_override_allows_dm(self) -> None:
        admin_dm = build_discord_access_context(
            SimpleNamespace(
                author=SimpleNamespace(id=42, roles=[]),
                guild=None,
                channel=SimpleNamespace(id=50, parent_id=None),
            ),
            admin_user_ids=[42],
        )

        self.assertTrue(
            is_discord_chat_access_allowed(admin_dm, question_guild_ids=[])
        )

    def test_discord_guild_administrator_permission_does_not_grant_app_admin(self) -> None:
        access = build_discord_access_context(
            SimpleNamespace(
                author=SimpleNamespace(
                    id=7,
                    roles=[],
                    guild_permissions=SimpleNamespace(administrator=True),
                ),
                guild=SimpleNamespace(id=1),
                channel=SimpleNamespace(id=10, parent_id=None),
            ),
            admin_user_ids=[42],
        )

        self.assertFalse(access.is_admin)


if __name__ == "__main__":
    unittest.main()
