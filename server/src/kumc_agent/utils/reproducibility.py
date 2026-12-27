"""Read-only, credential-free inventory for reproducible search experiments."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys

from kumc_agent.config.load import load_runtime_config
from kumc_agent.config.schema import RuntimeConfig


def fingerprint(value: object) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode()).hexdigest()


def public_runtime_config(config: RuntimeConfig) -> dict[str, object]:
    """Explicitly select noncredential sections; never serialize IntegrationSection."""
    claw = config.integrations.openclaw
    return {
        "rag": asdict(config.rag),
        "retrieval": asdict(config.features.retrieval),
        "sources": asdict(config.features.sources),
        "providers": asdict(config.providers),
        "indexing": asdict(config.indexing),
        "heavy": asdict(config.heavy),
        "source_max_count": config.app.source_max_count,
        "openclaw": {
            "enabled": claw.enabled,
            "model": claw.model,
            "reasoning_effort": claw.reasoning_effort,
            "rag_worker_enabled": claw.rag_worker_enabled,
            "rag_direct_answer_enabled": claw.rag_direct_answer_enabled,
            "timeout_seconds": claw.timeout_seconds,
            "history_max_turns": claw.history_max_turns,
            "history_max_characters": claw.history_max_characters,
        },
        "access_policy_hash": fingerprint({
            "security": asdict(config.security),
            "source_guilds": config.integrations.discord.source_guild_allow_list,
            "drive_root": config.integrations.drive.folder_id,
        }),
    }


def source_hashes(base_dir: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for folder in ("src", "configs", "assets/prompts"):
        for path in sorted((base_dir / folder).rglob("*")):
            if (path.is_file() and path.suffix in {".py", ".mjs", ".yaml", ".md", ".json"}
                    and "__pycache__" not in path.parts):
                result[path.relative_to(base_dir).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def execution_source_hashes() -> dict[str, str]:
    """Hash the imported implementation even when config/data live elsewhere."""
    source_root = Path(__file__).resolve().parent.parent.parent
    if source_root.name != "src":
        return {}  # Inventory scripts may also be streamed to python's stdin.
    return {
        path.relative_to(source_root.parent).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(source_root.rglob("*"))
        if path.is_file() and path.suffix in {".py", ".mjs"} and "__pycache__" not in path.parts
    }


def runtime_fingerprint(config: RuntimeConfig) -> str:
    return fingerprint({
        "config": public_runtime_config(config),
        "files": source_hashes(config.base_dir),
        "executed_sources": execution_source_hashes(),
    })


def capture_runtime_inventory(base_dir: Path) -> dict[str, object]:
    base_dir = base_dir.resolve()
    config = load_runtime_config(base_dir=base_dir)
    public = public_runtime_config(config)
    hashes = source_hashes(base_dir)
    versions: dict[str, str | None] = {}
    for package in ("numpy", "openai", "google-genai", "faiss-cpu", "sudachipy", "sentence-transformers", "ragas"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    try:
        git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=base_dir, capture_output=True, text=True, timeout=5)
        revision = git.stdout.strip() if git.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        revision = None
    pointer_path = config.app.index_dir / "current.json"
    pointer = json.loads(pointer_path.read_text()) if pointer_path.is_file() else None
    index: dict[str, object] = {"pointer": pointer}
    if pointer is not None:
        from kumc_agent.features.indexing.paths import IndexSnapshotResolver

        # Validate confinement and the manifest hash; do not silently use an older generation.
        snapshot = IndexSnapshotResolver(index_root=config.app.index_dir).resolve_payload(pointer)
        manifest = json.loads(snapshot.manifest_path.read_text()) if snapshot.manifest_path else {}
        index.update({"build": manifest.get("build"), "manifest_sha256": snapshot.manifest_sha256})
    claw = config.integrations.openclaw
    problems = []
    if claw.enabled and claw.rag_worker_enabled and not claw.model.lower().startswith("openai/"):
        problems.append("worker_model_missing" if not claw.model.strip() else "worker_model_provider_unsupported")
    return {
        "schema_version": 1,
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "scope": "configuration_reloaded_from_disk_not_attestation_of_running_process",
        "git_sha": revision,
        "python": sys.version.split()[0],
        "packages": versions,
        "configuration": public,
        "config_hash": fingerprint(public),
        "source_hashes": hashes,
        "source_hash": fingerprint(hashes),
        "executed_source_hashes": execution_source_hashes(),
        "runtime_fingerprint": runtime_fingerprint(config),
        "index": index,
        "openclaw_model_env_present": "KUMC_OPENCLAW_MODEL" in os.environ,
        "runtime_preflight_issues": problems,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    payload = json.dumps(capture_runtime_inventory(args.base_dir), ensure_ascii=False, indent=2, default=str) + "\n"
    if args.output is None:
        print(payload, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload)


if __name__ == "__main__":
    main()
