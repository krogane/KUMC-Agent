from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any


class OpenClawOwnershipConflictError(RuntimeError):
    """An external OpenClaw ingress or index cron conflicts with KUMC ownership."""


@dataclass(frozen=True)
class OpenClawOwnershipCheck:
    checked_config_paths: tuple[Path, ...]
    checked_cron_paths: tuple[Path, ...]


def assert_kumc_runtime_ownership(
    *,
    base_dir: Path,
    environ: Mapping[str, str] | None = None,
    home_dir: Path | None = None,
) -> OpenClawOwnershipCheck:
    """Fail closed when OpenClaw is configured as a second ingress/scheduler.

    KUMC owns Discord text ingress and automatic index scheduling in every mode.
    OpenClaw is therefore allowed only as the CLI-backed agent runtime.
    """

    environment = environ if environ is not None else os.environ
    roots = _discover_state_roots(
        base_dir=Path(base_dir),
        environ=environment,
        home_dir=home_dir,
    )
    config_paths = [root / "openclaw.json" for root in roots]
    explicit_config = str(environment.get("OPENCLAW_CONFIG_PATH") or "").strip()
    if explicit_config:
        config_paths.append(Path(explicit_config).expanduser())
    config_paths = _unique_existing_paths(config_paths)

    cron_paths = _unique_existing_paths(
        [
            candidate
            for root in roots
            for candidate in (
                root / "cron" / "jobs.json",
                root / "cron.json",
            )
        ]
    )

    conflicts: list[str] = []
    for path in config_paths:
        payload = _read_json_object(path, label="OpenClaw config")
        if _discord_adapter_enabled(payload):
            conflicts.append(f"discord_adapter:{path}")
        if _active_kumc_index_cron(payload.get("cron")):
            conflicts.append(f"index_cron:{path}")

    for path in cron_paths:
        payload = _read_json_value(path, label="OpenClaw cron state")
        if _active_kumc_index_cron(payload):
            conflicts.append(f"index_cron:{path}")

    if conflicts:
        joined = ", ".join(conflicts)
        raise OpenClawOwnershipConflictError(
            "KUMC owns Discord ingress and auto-index scheduling; disable the "
            f"conflicting OpenClaw integration(s): {joined}"
        )

    return OpenClawOwnershipCheck(
        checked_config_paths=tuple(config_paths),
        checked_cron_paths=tuple(cron_paths),
    )


def _discover_state_roots(
    *,
    base_dir: Path,
    environ: Mapping[str, str],
    home_dir: Path | None,
) -> list[Path]:
    candidates = [base_dir / ".openclaw"]
    explicit_state_dir = str(environ.get("OPENCLAW_STATE_DIR") or "").strip()
    if explicit_state_dir:
        candidates.append(Path(explicit_state_dir).expanduser())
    resolved_home = Path(home_dir) if home_dir is not None else Path.home()
    candidates.append(resolved_home / ".openclaw")

    unique: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        resolved = candidate.expanduser().resolve(strict=False)
        key = str(resolved)
        if key in seen:
            continue
        seen.add(key)
        unique.append(resolved)
    return unique


def _unique_existing_paths(paths: list[Path]) -> list[Path]:
    unique: list[Path] = []
    seen: set[str] = set()
    for path in paths:
        expanded = path.expanduser()
        if not expanded.is_file():
            continue
        resolved = expanded.resolve()
        key = str(resolved)
        if key in seen:
            continue
        seen.add(key)
        unique.append(resolved)
    return unique


def _read_json_object(path: Path, *, label: str) -> dict[str, Any]:
    payload = _read_json_value(path, label=label)
    if not isinstance(payload, dict):
        raise OpenClawOwnershipConflictError(f"{label} root must be an object: {path}")
    return payload


def _read_json_value(path: Path, *, label: str) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise OpenClawOwnershipConflictError(f"Unable to validate {label}: {path}") from exc


def _discord_adapter_enabled(payload: dict[str, Any]) -> bool:
    channels = payload.get("channels")
    if isinstance(channels, dict) and "discord" in channels:
        if _entry_enabled(channels.get("discord")):
            return True

    plugins = payload.get("plugins")
    if not isinstance(plugins, dict):
        return False
    entries = plugins.get("entries")
    if not isinstance(entries, dict) or "discord" not in entries:
        return False
    return _entry_enabled(entries.get("discord"))


def _entry_enabled(value: object) -> bool:
    if value is False or value is None:
        return False
    if isinstance(value, dict):
        return value.get("enabled") is not False
    return bool(value)


def _active_kumc_index_cron(value: object) -> bool:
    if value is None:
        return False
    if isinstance(value, dict):
        if value.get("enabled") is False:
            return False
        if _looks_like_cron_job(value) and _contains_kumc_index_command(value):
            return True
        return any(_active_kumc_index_cron(item) for item in value.values())
    if isinstance(value, list):
        return any(_active_kumc_index_cron(item) for item in value)
    return False


def _looks_like_cron_job(value: dict[object, object]) -> bool:
    job_keys = {
        "action",
        "args",
        "command",
        "message",
        "payload",
        "prompt",
        "text",
    }
    return any(str(key).lower() in job_keys for key in value)


def _contains_kumc_index_command(value: object) -> bool:
    strings = " ".join(_collect_strings(value)).lower()
    kumc_markers = ("kumc-agent", "kumc_agent", "kumc agent")
    index_markers = (
        "auto-index",
        "auto_index",
        "build-index",
        "build_index",
        "index update",
        "indexing",
        " tool index",
    )
    return any(marker in strings for marker in kumc_markers) and any(
        marker in strings for marker in index_markers
    )


def _collect_strings(value: object) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        output: list[str] = []
        for key, item in value.items():
            output.append(str(key))
            output.extend(_collect_strings(item))
        return output
    if isinstance(value, list):
        output = []
        for item in value:
            output.extend(_collect_strings(item))
        return output
    return []
