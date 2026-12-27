from __future__ import annotations

import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from kumc_agent.infra.loaders.discord import DiscordLoader


class DiscordLoaderSourceScopeTests(unittest.TestCase):
    def test_empty_source_allowlist_skips_discord_connection(self) -> None:
        async def _download_discord_messages(**kwargs: object) -> object:  # noqa: ARG001
            raise AssertionError("Discord download must not run with an empty source list")

        fake_impl = types.ModuleType("kumc_agent.infra.loaders.discord_impl")
        fake_impl.download_discord_messages = _download_discord_messages  # type: ignore[attr-defined]

        with tempfile.TemporaryDirectory() as tmp, patch.dict(
            sys.modules,
            {"kumc_agent.infra.loaders.discord_impl": fake_impl},
        ):
            loader = DiscordLoader(
                bot_token="token",
                raw_dir=Path(tmp),
                source_guild_ids=[],
            )
            self.assertEqual(loader.load(), 0)

    def test_source_allowlist_is_independent_input(self) -> None:
        received: dict[str, object] = {}

        async def _download_discord_messages(**kwargs: object) -> object:
            received.update(kwargs)
            return types.SimpleNamespace(messages=2)

        fake_impl = types.ModuleType("kumc_agent.infra.loaders.discord_impl")
        fake_impl.download_discord_messages = _download_discord_messages  # type: ignore[attr-defined]

        with tempfile.TemporaryDirectory() as tmp, patch.dict(
            sys.modules,
            {"kumc_agent.infra.loaders.discord_impl": fake_impl},
        ):
            loader = DiscordLoader(
                bot_token="token",
                raw_dir=Path(tmp),
                source_guild_ids=[101, 202],
            )
            self.assertEqual(loader.load(), 2)

        self.assertEqual(received["source_guild_ids"], {101, 202})


if __name__ == "__main__":
    unittest.main()
