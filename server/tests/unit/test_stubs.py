from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from kumc_agent.frontends.http.app import main as http_main


class StubTests(unittest.TestCase):
    def test_http_stub(self) -> None:
        with self.assertRaises(NotImplementedError):
            http_main()


if __name__ == "__main__":
    unittest.main()
