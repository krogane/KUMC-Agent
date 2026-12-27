"""Verify the candidate freeze before exposing held-out evaluation inputs."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from kumc_agent.utils.reproducibility import capture_runtime_inventory, fingerprint


def inventory_identity(inventory: dict) -> dict:
    return {"config_hash": inventory["config_hash"], "source_hash": inventory["source_hash"],
            "executed_source_hash": fingerprint(inventory["executed_source_hashes"]),
            "index_manifest_sha256": inventory["index"].get("manifest_sha256")}


def verify_freeze(manifest_path: Path, base_dir: Path, input_path: Path, *, input_kind: str) -> None:
    frozen = json.loads(manifest_path.read_text())
    expected = frozen["profiles"].get(base_dir.name)
    if expected is None:
        raise ValueError("Profile was not frozen for final evaluation")
    current = inventory_identity(capture_runtime_inventory(base_dir))
    if current != expected:
        raise ValueError("Frozen implementation, settings, prompts or index changed")
    actual = hashlib.sha256(input_path.read_bytes()).hexdigest()
    if actual != frozen["sealed_" + input_kind + "_sha256"]:
        raise ValueError("Held-out evaluation input differs from the frozen dataset")
