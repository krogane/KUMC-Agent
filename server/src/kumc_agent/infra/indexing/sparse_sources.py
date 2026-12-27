from __future__ import annotations

from pathlib import Path

from kumc_agent.infra.indexing.config import AppConfig

BASE_SOURCE_DIRS = (
    "docs",
    "sheets",
    "messages",
    "x",
    "hatenablog",
    "crafters_colony",
)
SECOND_REC_SOURCE_DIRS = (
    "docs",
    "sheets",
    "messages",
    "x",
    "hatenablog",
    "crafters_colony",
)


def first_rec_chunk_dirs(config: AppConfig) -> list[Path]:
    dirs: list[Path] = []
    for name in BASE_SOURCE_DIRS:
        candidate = config.first_rec_chunk_dir / name
        if candidate.exists():
            dirs.append(candidate)
    return dirs


def second_rec_chunk_dirs(config: AppConfig) -> list[Path]:
    if not config.second_rec_enabled:
        return first_rec_chunk_dirs(config)

    dirs: list[Path] = []
    for name in SECOND_REC_SOURCE_DIRS:
        candidate = config.second_rec_chunk_dir / name
        if candidate.exists():
            dirs.append(candidate)
    return dirs


def sparse_second_rec_chunk_dirs(config: AppConfig) -> list[Path]:
    if not config.second_rec_enabled:
        return first_rec_chunk_dirs(config)

    dirs: list[Path] = []
    for name in SECOND_REC_SOURCE_DIRS:
        candidate = config.sparse_second_rec_chunk_dir / name
        if candidate.exists():
            dirs.append(candidate)
    if dirs:
        return dirs
    return second_rec_chunk_dirs(config)


def sparse_chunk_dirs(config: AppConfig) -> list[Path]:
    dirs: list[Path] = []

    if config.second_rec_enabled:
        sparse_second_rec_dirs: list[Path] = []
        for name in SECOND_REC_SOURCE_DIRS:
            candidate = config.sparse_second_rec_chunk_dir / name
            if candidate.exists():
                sparse_second_rec_dirs.append(candidate)
        if sparse_second_rec_dirs:
            dirs.extend(sparse_second_rec_dirs)
        else:
            for name in SECOND_REC_SOURCE_DIRS:
                fallback = config.second_rec_chunk_dir / name
                if fallback.exists():
                    dirs.append(fallback)
    else:
        for name in BASE_SOURCE_DIRS:
            candidate = config.first_rec_chunk_dir / name
            if candidate.exists():
                dirs.append(candidate)

    return dirs
