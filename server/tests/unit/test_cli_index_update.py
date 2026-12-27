from __future__ import annotations

from contextlib import redirect_stderr
from io import StringIO
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from kumc_agent.cli import main
from kumc_agent.usecases.indexing.update import UpdateIndexRequest


class CliIndexUpdateTests(unittest.TestCase):
    def test_build_rejects_unknown_stage_before_runtime_construction(self) -> None:
        stderr = StringIO()
        with (
            patch.object(
                sys,
                "argv",
                ["kumc-agent", "index", "build", "--stage", "typo"],
            ),
            patch("kumc_agent.cli.build_runtime_context") as build_runtime,
            redirect_stderr(stderr),
        ):
            with self.assertRaises(SystemExit) as ctx:
                main()

        self.assertEqual(2, ctx.exception.code)
        self.assertIn("invalid choice", stderr.getvalue())
        build_runtime.assert_not_called()

    def test_build_rejects_full_rebuild_with_stage_before_runtime_construction(
        self,
    ) -> None:
        stderr = StringIO()
        with (
            patch.object(
                sys,
                "argv",
                [
                    "kumc-agent",
                    "index",
                    "build",
                    "--full-rebuild",
                    "--stage",
                    "summary",
                ],
            ),
            patch("kumc_agent.cli.build_runtime_context") as build_runtime,
            redirect_stderr(stderr),
        ):
            with self.assertRaises(SystemExit) as ctx:
                main()

        self.assertEqual(2, ctx.exception.code)
        self.assertIn("cannot be combined with --stage", stderr.getvalue())
        build_runtime.assert_not_called()

    def test_update_rejects_build_only_options_before_runtime_construction(self) -> None:
        cases = (
            (["--full-rebuild"], "use index build --full-rebuild"),
            (["--stage", "dense"], "use index build --stage"),
        )
        for options, expected_hint in cases:
            with self.subTest(options=options):
                stderr = StringIO()
                with (
                    patch.object(
                        sys,
                        "argv",
                        ["kumc-agent", "index", "update", *options],
                    ),
                    patch("kumc_agent.cli.build_runtime_context") as build_runtime,
                    redirect_stderr(stderr),
                ):
                    with self.assertRaises(SystemExit) as ctx:
                        main()

                self.assertEqual(2, ctx.exception.code)
                self.assertIn(expected_hint, stderr.getvalue())
                build_runtime.assert_not_called()

    def test_update_uses_incremental_usecase_and_emits_incremental_metadata(self) -> None:
        result = SimpleNamespace(
            loaded_sources=3,
            documents=4,
            chunks=5,
            index_dir=ROOT / "data" / "index" / "releases" / "snapshot-1",
            snapshot_id="snapshot-1",
            previous_snapshot_id="snapshot-0",
            manifest_path=ROOT / "data" / "index" / "manifest.json",
            validation={"valid": True},
            operation="update",
            status="skipped",
            published=False,
            skip_reason="no_source_or_index_contract_changes",
            source_manifest_hash="manifest-hash",
            change_summary={"added": 0, "updated": 0, "deleted": 0},
            embedding={"status": "skipped"},
            metadata={"current_snapshot_reused": True},
        )
        update_index = Mock()
        update_index.execute.return_value = result
        build_index = Mock()
        context = SimpleNamespace(
            config=SimpleNamespace(
                base_dir=ROOT,
                app=SimpleNamespace(log_level="INFO"),
            ),
            update_index=update_index,
            build_index=build_index,
        )

        with (
            patch.object(
                sys,
                "argv",
                ["kumc-agent", "index", "update", "--no-refresh-sources"],
            ),
            patch("kumc_agent.cli.build_runtime_context", return_value=context),
            patch("kumc_agent.cli.configure_logging"),
            patch("builtins.print") as print_mock,
        ):
            main()

        update_index.execute.assert_called_once()
        request = update_index.execute.call_args.args[0]
        self.assertIsInstance(request, UpdateIndexRequest)
        self.assertFalse(request.refresh_sources)
        self.assertFalse(request.full_rebuild)
        self.assertIsNone(request.stage_selection)
        build_index.execute.assert_not_called()

        payload = json.loads(print_mock.call_args.args[0])
        self.assertEqual(3, payload["loaded_sources"])
        self.assertEqual(4, payload["documents"])
        self.assertEqual(5, payload["chunks"])
        self.assertEqual("snapshot-1", payload["snapshot_id"])
        self.assertEqual("snapshot-0", payload["previous_snapshot_id"])
        self.assertEqual({"valid": True}, payload["validation"])
        self.assertEqual("update", payload["operation"])
        self.assertEqual("skipped", payload["status"])
        self.assertFalse(payload["published"])
        self.assertEqual(
            "no_source_or_index_contract_changes",
            payload["skip_reason"],
        )
        self.assertEqual("manifest-hash", payload["source_manifest_hash"])
        self.assertEqual(
            {"added": 0, "updated": 0, "deleted": 0},
            payload["change_summary"],
        )
        self.assertEqual({"status": "skipped"}, payload["embedding"])
        self.assertEqual(
            {"current_snapshot_reused": True},
            payload["metadata"],
        )


if __name__ == "__main__":
    unittest.main()
