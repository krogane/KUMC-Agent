from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import uuid
from zoneinfo import ZoneInfo

from kumc_agent.domain.policies.access_scope import default_access_scope

logger = logging.getLogger(__name__)

_JST = ZoneInfo("Asia/Tokyo")
_TWEET_ASSIGN_HEAD_RE = re.compile(r"window\.YTD\.tweets\.part\d+\s*=", re.MULTILINE)
_STATUS_URL_RE = re.compile(
    r"https?://(?:x|twitter)\.com/(?P<handle>[A-Za-z0-9_]+)/status/(?P<id>\d+)",
    re.IGNORECASE,
)
_INVENTORY_STATE_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class XConvertStats:
    files: int = 0
    posts: int = 0
    skipped_invalid: int = 0


def convert_x_tweets_js_to_jsonl(
    *,
    raw_x_dir: Path,
    output_path: Path,
    skip_existing: bool,
    update_existing: bool,
    sync_deleted: bool,
) -> XConvertStats:
    raw_x_dir.mkdir(parents=True, exist_ok=True)
    input_files, input_inventory, inventory_fingerprint = _snapshot_input_inventory(
        raw_x_dir
    )
    state_path = _inventory_state_path(output_path)
    if not input_files:
        if sync_deleted:
            if output_path.exists():
                output_path.unlink()
                logger.info("Removed stale X posts output: %s", output_path.name)
            _write_inventory_state_atomic(
                state_path,
                _build_inventory_state(
                    inventory=input_inventory,
                    inventory_fingerprint=inventory_fingerprint,
                    output_sha256=None,
                ),
            )
        logger.info("No tweets*.js found under %s. Skipping X conversion.", raw_x_dir)
        return XConvertStats(files=0, posts=0, skipped_invalid=0)

    output_exists = output_path.exists()
    if (
        output_exists
        and (skip_existing or update_existing)
        and _inventory_state_is_current(
            state_path=state_path,
            output_path=output_path,
            inventory_fingerprint=inventory_fingerprint,
        )
    ):
        logger.info("Skip X conversion (up-to-date): %s", output_path.name)
        return XConvertStats(files=len(input_files), posts=0, skipped_invalid=0)

    posts_by_id: dict[str, tuple[datetime, dict[str, object]]] = {}
    skipped_invalid = 0
    parse_failures: list[Exception] = []
    for path in input_files:
        try:
            entries = _load_tweet_entries(path)
        except Exception as exc:
            logger.warning("Failed to parse X archive file %s", path, exc_info=True)
            parse_failures.append(exc)
            continue
        for entry in entries:
            tweet = entry.get("tweet")
            if not isinstance(tweet, dict):
                skipped_invalid += 1
                continue
            parsed = _convert_tweet(tweet)
            if parsed is None:
                skipped_invalid += 1
                continue
            post_id = str(parsed["id"])
            current = posts_by_id.get(post_id)
            if current is None or parsed["created_at"] >= current[0]:
                posts_by_id[post_id] = (parsed["created_at"], parsed["record"])

    if parse_failures or skipped_invalid:
        cause = parse_failures[0] if parse_failures else None
        error = RuntimeError(
            "X archive refresh is incomplete "
            f"(parse_failures={len(parse_failures)} invalid_posts={skipped_invalid})"
        )
        if cause is not None:
            raise error from cause
        raise error

    ordered = sorted(
        posts_by_id.values(),
        key=lambda item: (item[0], str(item[1].get("metadata", {}).get("message_id", ""))),
    )
    (
        final_input_files,
        final_input_inventory,
        final_inventory_fingerprint,
    ) = _snapshot_input_inventory(raw_x_dir)
    if (
        final_input_files != input_files
        or final_inventory_fingerprint != inventory_fingerprint
    ):
        raise RuntimeError("X archive inventory changed during refresh")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = output_path.with_name(
        f".{output_path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    )
    temporary_state = state_path.with_name(
        f".{state_path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    )
    try:
        with temporary_output.open("w", encoding="utf-8") as fw:
            for _, record in ordered:
                fw.write(json.dumps(record, ensure_ascii=False) + "\n")
            fw.flush()
            os.fsync(fw.fileno())
        output_sha256 = _sha256_file(temporary_output)
        _write_json_file(
            temporary_state,
            _build_inventory_state(
                inventory=final_input_inventory,
                inventory_fingerprint=final_inventory_fingerprint,
                output_sha256=output_sha256,
            ),
        )
        # The state is the commit marker. Replacing the output first means a
        # process interruption cannot leave a new state claiming an old output.
        os.replace(temporary_output, output_path)
        os.replace(temporary_state, state_path)
        _fsync_directory(output_path.parent)
    finally:
        temporary_output.unlink(missing_ok=True)
        temporary_state.unlink(missing_ok=True)

    stats = XConvertStats(
        files=len(input_files),
        posts=len(ordered),
        skipped_invalid=skipped_invalid,
    )
    logger.info(
        "Converted X archive -> %s (files=%d posts=%d skipped=%d)",
        output_path,
        stats.files,
        stats.posts,
        stats.skipped_invalid,
    )
    return stats


def _inventory_state_path(output_path: Path) -> Path:
    return output_path.with_suffix(output_path.suffix + ".state.json")


def _snapshot_input_inventory(
    raw_x_dir: Path,
) -> tuple[list[Path], list[dict[str, object]], str]:
    input_files = sorted(
        (
            path
            for path in raw_x_dir.rglob("tweets*.js")
            if path.is_file()
        ),
        key=lambda path: path.relative_to(raw_x_dir).as_posix(),
    )
    inventory: list[dict[str, object]] = []
    for path in input_files:
        stat = path.stat()
        inventory.append(
            {
                "path": path.relative_to(raw_x_dir).as_posix(),
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
                "sha256": _sha256_file(path),
            }
        )
    encoded = json.dumps(
        inventory,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return input_files, inventory, hashlib.sha256(encoded).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _build_inventory_state(
    *,
    inventory: list[dict[str, object]],
    inventory_fingerprint: str,
    output_sha256: str | None,
) -> dict[str, object]:
    return {
        "schema_version": _INVENTORY_STATE_SCHEMA_VERSION,
        "inventory_fingerprint": inventory_fingerprint,
        "inputs": inventory,
        "output": {
            "present": output_sha256 is not None,
            "sha256": output_sha256,
        },
    }


def _inventory_state_is_current(
    *,
    state_path: Path,
    output_path: Path,
    inventory_fingerprint: str,
) -> bool:
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(state, dict):
        return False
    if state.get("schema_version") != _INVENTORY_STATE_SCHEMA_VERSION:
        return False
    if state.get("inventory_fingerprint") != inventory_fingerprint:
        return False
    output = state.get("output")
    if not isinstance(output, dict) or output.get("present") is not True:
        return False
    expected_output_sha256 = output.get("sha256")
    if not isinstance(expected_output_sha256, str):
        return False
    try:
        return _sha256_file(output_path) == expected_output_sha256
    except OSError:
        return False


def _write_inventory_state_atomic(
    state_path: Path,
    state: dict[str, object],
) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = state_path.with_name(
        f".{state_path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    )
    try:
        _write_json_file(temporary, state)
        os.replace(temporary, state_path)
        _fsync_directory(state_path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def _write_json_file(path: Path, payload: dict[str, object]) -> None:
    with path.open("w", encoding="utf-8") as destination:
        json.dump(payload, destination, ensure_ascii=False, sort_keys=True)
        destination.write("\n")
        destination.flush()
        os.fsync(destination.fileno())


def _fsync_directory(path: Path) -> None:
    try:
        descriptor = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _load_tweet_entries(path: Path) -> list[dict[str, object]]:
    text = path.read_text(encoding="utf-8")
    decoder = json.JSONDecoder()
    entries: list[dict[str, object]] = []
    assignment_count = 0
    for match in _TWEET_ASSIGN_HEAD_RE.finditer(text):
        assignment_count += 1
        start = match.end()
        while start < len(text) and text[start].isspace():
            start += 1
        if start >= len(text) or text[start] != "[":
            raise ValueError(f"X archive assignment is not an array: {path}")
        try:
            data, _ = decoder.raw_decode(text[start:])
        except json.JSONDecodeError as exc:
            raise ValueError(f"X archive JSON is invalid: {path}") from exc
        if not isinstance(data, list):
            raise ValueError(f"X archive assignment is not a list: {path}")
        for item in data:
            if not isinstance(item, dict):
                raise ValueError(f"X archive contains a non-object entry: {path}")
            entries.append(item)
    if assignment_count == 0:
        raise ValueError(f"X archive contains no tweets assignment: {path}")
    return entries


def _convert_tweet(tweet: dict[str, object]) -> dict[str, object] | None:
    tweet_id = str(tweet.get("id_str") or tweet.get("id") or "").strip()
    if not tweet_id:
        return None
    text = str(tweet.get("full_text") or tweet.get("text") or "").strip()
    if not text:
        return None
    created_at_raw = str(tweet.get("created_at") or "").strip()
    created_at = _parse_created_at(created_at_raw)
    if created_at is None:
        return None

    handle = _extract_author_handle(tweet)
    author_name = f"@{handle}" if handle else "unknown"
    source_date = created_at.astimezone(_JST).strftime("%Y/%m/%d")
    canonical_url = (
        f"https://x.com/{handle}/status/{tweet_id}"
        if handle
        else f"https://x.com/i/web/status/{tweet_id}"
    )
    metadata: dict[str, object] = {
        "source_type": "x_posts",
        "source_file_name": "x/posts",
        "source_date": source_date,
        "guild_id": "x",
        "guild_name": "X",
        "category_id": "",
        "category_name": "",
        "channel_id": "posts",
        "channel_name": "X posts",
        "message_id": tweet_id,
        "message_timestamp": created_at.astimezone(timezone.utc).isoformat(),
        "author_id": "",
        "author_name": author_name,
        "x_post_id": tweet_id,
        "x_post_url": canonical_url,
        "x_author_handle": handle or "",
        "access_scope": default_access_scope(source_type="x_posts"),
    }
    return {
        "id": tweet_id,
        "created_at": created_at,
        "record": {"text": text, "metadata": metadata},
    }


def _parse_created_at(value: str) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.strptime(value, "%a %b %d %H:%M:%S %z %Y")
    except ValueError:
        return None


def _extract_author_handle(tweet: dict[str, object]) -> str | None:
    for url in _collect_candidate_urls(tweet):
        match = _STATUS_URL_RE.search(url)
        if not match:
            continue
        handle = (match.group("handle") or "").strip()
        status_id = (match.group("id") or "").strip()
        tweet_id = str(tweet.get("id_str") or tweet.get("id") or "").strip()
        if handle and status_id and status_id == tweet_id:
            return handle
    return None


def _collect_candidate_urls(tweet: dict[str, object]) -> list[str]:
    urls: list[str] = []
    entities = tweet.get("entities")
    if isinstance(entities, dict):
        urls.extend(_extract_urls_from_entity(entities))
    ext_entities = tweet.get("extended_entities")
    if isinstance(ext_entities, dict):
        urls.extend(_extract_urls_from_entity(ext_entities))
    return urls


def _extract_urls_from_entity(entity: dict[str, object]) -> list[str]:
    found: list[str] = []
    for key in ("urls", "media"):
        values = entity.get(key)
        if not isinstance(values, list):
            continue
        for item in values:
            if not isinstance(item, dict):
                continue
            expanded = str(item.get("expanded_url") or "").strip()
            if expanded:
                found.append(expanded)
            url = str(item.get("url") or "").strip()
            if url:
                found.append(url)
    return found
