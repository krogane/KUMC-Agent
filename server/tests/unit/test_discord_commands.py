from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from kumc_agent.frontends.discord.commands import (
    parse_command,
    parse_interaction_command,
    parse_message_command,
)


class DiscordCommandParseTests(unittest.TestCase):
    def test_chat_command(self) -> None:
        parsed = parse_command(
            content="/ai KUMCとは",
            prefix="/ai",
            index_command_prefix="/ai build-index",
        )
        self.assertEqual(parsed.kind, "chat")
        self.assertEqual(parsed.payload, "KUMCとは")

    def test_chat_fast_command(self) -> None:
        parsed = parse_command(
            content="/ai fast KUMCとは",
            prefix="/ai",
            index_command_prefix="/ai build-index",
        )
        self.assertEqual(parsed.kind, "chat")
        self.assertEqual(parsed.payload, "KUMCとは")
        self.assertTrue(parsed.force_fast_mode)

    def test_chat_heavy_command(self) -> None:
        parsed = parse_message_command(
            content="/ai heavy KUMCとは",
            prefix="/ai",
            index_command_prefix="/ai build-index",
        )
        self.assertEqual(parsed.kind, "chat")
        self.assertEqual(parsed.payload, "KUMCとは")
        self.assertTrue(parsed.force_heavy_mode)

    def test_special_channel_requires_slash_heavy_prefix(self) -> None:
        heavy = parse_message_command(
            content="/heavy KUMCとは",
            prefix="/ai",
            index_command_prefix="/ai build-index",
            is_special_channel=True,
        )
        bare = parse_message_command(
            content="heavy KUMCとは",
            prefix="/ai",
            index_command_prefix="/ai build-index",
            is_special_channel=True,
        )
        normal_channel = parse_message_command(
            content="/heavy KUMCとは",
            prefix="/ai",
            index_command_prefix="/ai build-index",
        )
        self.assertTrue(heavy.force_heavy_mode)
        self.assertEqual(heavy.payload, "KUMCとは")
        self.assertFalse(bare.force_heavy_mode)
        self.assertEqual(bare.payload, "heavy KUMCとは")
        self.assertEqual(normal_channel.kind, "none")

    def test_mention_heavy_and_custom_prefix(self) -> None:
        parsed = parse_message_command(
            content="<@123> deep KUMCとは",
            prefix="/ai",
            index_command_prefix="/ai build-index",
            heavy_prefix="/deep",
            bot_mention_prefixes=("<@123>", "<@!123>"),
        )
        self.assertEqual(parsed.kind, "chat")
        self.assertEqual(parsed.invocation, "mention")
        self.assertEqual(parsed.payload, "KUMCとは")
        self.assertTrue(parsed.force_heavy_mode)

    def test_custom_heavy_prefix_applies_to_slash_and_special_channel(self) -> None:
        slash = parse_message_command(
            content="/ai deep 質問",
            prefix="/ai",
            index_command_prefix="/ai build-index",
            heavy_prefix="/deep",
        )
        special = parse_message_command(
            content="/deep 質問",
            prefix="/ai",
            index_command_prefix="/ai build-index",
            heavy_prefix="/deep",
            is_special_channel=True,
        )
        self.assertTrue(slash.force_heavy_mode)
        self.assertTrue(special.force_heavy_mode)
        self.assertEqual(slash.payload, "質問")
        self.assertEqual(special.payload, "質問")

    def test_fast_heavy_conflict_and_empty_question_are_preserved_for_entry(self) -> None:
        conflict = parse_message_command(
            content="/ai heavy fast 質問",
            prefix="/ai",
            index_command_prefix="/ai build-index",
        )
        empty = parse_message_command(
            content="/ai heavy",
            prefix="/ai",
            index_command_prefix="/ai build-index",
        )
        self.assertTrue(conflict.force_fast_mode)
        self.assertTrue(conflict.force_heavy_mode)
        self.assertEqual(conflict.payload, "質問")
        self.assertEqual(empty.kind, "chat")
        self.assertEqual(empty.payload, "")
        self.assertTrue(empty.force_heavy_mode)

    def test_build_index_command(self) -> None:
        parsed = parse_command(
            content="/ai build-index",
            prefix="/ai",
            index_command_prefix="/ai build-index",
        )
        self.assertEqual(parsed.kind, "build_index")

    def test_stop_command(self) -> None:
        parsed = parse_command(
            content="/ai stop",
            prefix="/ai",
            index_command_prefix="/ai build-index",
        )
        self.assertEqual(parsed.kind, "stop")

    def test_interaction_build_index_subcommand(self) -> None:
        parsed = parse_interaction_command(
            name="ai",
            options=[
                {
                    "name": "build-index",
                    "type": 1,
                    "options": [],
                }
            ],
        )
        self.assertEqual(parsed.kind, "build_index")

    def test_interaction_build_index_action_option(self) -> None:
        parsed = parse_interaction_command(
            name="ai",
            options=[
                {
                    "name": "action",
                    "type": 3,
                    "value": "build-index",
                }
            ],
        )
        self.assertEqual(parsed.kind, "build_index")

    def test_interaction_stop_subcommand(self) -> None:
        parsed = parse_interaction_command(
            name="ai",
            options=[
                {
                    "name": "stop",
                    "type": 1,
                    "options": [],
                }
            ],
        )
        self.assertEqual(parsed.kind, "stop")

    def test_interaction_stop_action_option(self) -> None:
        parsed = parse_interaction_command(
            name="ai",
            options=[
                {
                    "name": "action",
                    "type": 3,
                    "value": "stop",
                }
            ],
        )
        self.assertEqual(parsed.kind, "stop")


if __name__ == "__main__":
    unittest.main()
