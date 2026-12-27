from __future__ import annotations

import shutil
from pathlib import Path


def summary_chunk_dir(chunks_root: Path) -> Path:
    """Resolve a live or staged layout without renaming existing data on startup."""
    current = chunks_root / "summary_chunk"
    legacy = chunks_root / "summery_chunk"
    for candidate in (current, legacy):
        if candidate.is_symlink():
            raise ValueError("Summary chunk directory must not be a symbolic link.")
        if candidate.is_dir():
            return candidate
        if candidate.exists():
            raise NotADirectoryError(candidate)
    return current


def migrate_summery_chunk_dir(*, base_dir: Path) -> None:
    """Explicit maintenance only. Runtime initialization must never call this."""
    chunks_dir = base_dir / "data" / "chunks"
    legacy_dir = chunks_dir / "summery_chunk"
    current_dir = chunks_dir / "summary_chunk"
    if not legacy_dir.exists():
        return
    if current_dir.exists():
        return
    current_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(legacy_dir), str(current_dir))
