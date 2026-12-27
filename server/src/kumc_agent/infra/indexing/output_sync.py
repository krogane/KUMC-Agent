from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def cleanup_stale_jsonl_outputs(
    *,
    output_dir: Path,
    expected_names: set[str],
) -> None:
    """Remove derived JSONL artifacts whose source file is no longer active."""

    failures: list[str] = []
    for path in output_dir.glob("*.jsonl"):
        if path.name in expected_names:
            continue
        try:
            path.unlink()
            logger.info("Removed stale chunk output: %s", path.name)
            _remove_mtime_sidecar(path)
        except Exception as exc:
            logger.warning("Failed to remove stale chunk output %s: %s", path.name, exc)
            failures.append(f"{path}: {exc}")
    for sidecar in output_dir.glob("*.jsonl.mtime.json"):
        chunk_name = sidecar.name[: -len(".mtime.json")]
        if chunk_name in expected_names:
            continue
        try:
            sidecar.unlink()
            logger.info("Removed stale chunk mtime sidecar: %s", sidecar.name)
        except Exception as exc:
            logger.warning(
                "Failed to remove stale chunk mtime sidecar %s: %s",
                sidecar.name,
                exc,
            )
            failures.append(f"{sidecar}: {exc}")

    if failures:
        raise RuntimeError(
            "Failed to remove stale derived artifacts: " + "; ".join(failures)
        )


def _remove_mtime_sidecar(chunk_path: Path) -> None:
    sidecar = chunk_path.with_suffix(chunk_path.suffix + ".mtime.json")
    if not sidecar.exists():
        return
    sidecar.unlink()
    logger.info("Removed stale chunk mtime sidecar: %s", sidecar.name)
