import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from kumc_agent.usecases.eval.frozen_candidate import inventory_identity, verify_freeze


class FrozenSearchCandidateTests(unittest.TestCase):
    def test_configuration_drift_blocks_final_evaluation(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp) / "candidate"
            cases = Path(temp) / "cases.jsonl"
            cases.write_text("sealed inputs")
            inv = dict(config_hash="a", source_hash="b", executed_source_hashes={"src/app.py": "c"}, index={"manifest_sha256": "d"})
            manifest = Path(temp) / "frozen.json"
            manifest.write_text(json.dumps({"profiles": {"candidate": inventory_identity(inv)},
                "sealed_cases_sha256": hashlib.sha256(cases.read_bytes()).hexdigest()}))
            with patch("kumc_agent.usecases.eval.frozen_candidate.capture_runtime_inventory", return_value=inv):
                verify_freeze(manifest, base, cases, input_kind="cases")
                inv["config_hash"] = "changed"
                with self.assertRaises(ValueError):
                    verify_freeze(manifest, base, cases, input_kind="cases")

    def test_modified_final_inputs_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp) / "candidate"
            cases = Path(temp) / "cases.jsonl"
            cases.write_text("changed sealed input")
            inv = dict(config_hash="a", source_hash="b", executed_source_hashes={}, index={})
            manifest = Path(temp) / "frozen.json"
            manifest.write_text(json.dumps({"profiles": {"candidate": inventory_identity(inv)}, "sealed_cases_sha256": "old"}))
            with patch("kumc_agent.usecases.eval.frozen_candidate.capture_runtime_inventory", return_value=inv), self.assertRaises(ValueError):
                verify_freeze(manifest, base, cases, input_kind="cases")


if __name__ == "__main__":
    unittest.main()
