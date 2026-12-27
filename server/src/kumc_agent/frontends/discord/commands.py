from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class ParsedCommand:
    kind: str
    payload: str = ""
    force_fast_mode: bool = False
    force_heavy_mode: bool = False
    invocation: str = "none"


def heavy_mode_modifier(command_prefix: str) -> str:
    return str(command_prefix or "").strip().removeprefix("/").lower()


def strip_chat_mode_prefixes(
    query: str,
    *,
    heavy_prefix: str = "/heavy",
    allow_heavy: bool = True,
) -> tuple[str, bool, bool]:
    normalized = (query or "").strip()
    if not normalized:
        return "", False, False
    force_fast_mode = False
    force_heavy_mode = False
    heavy_modifier = heavy_mode_modifier(heavy_prefix)
    while normalized:
        parts = normalized.split(maxsplit=1)
        modifier = parts[0].strip().lower()
        if modifier == "fast":
            force_fast_mode = True
        elif allow_heavy and heavy_modifier and modifier == heavy_modifier:
            force_heavy_mode = True
        else:
            break
        normalized = parts[1].strip() if len(parts) == 2 else ""
    return normalized, force_fast_mode, force_heavy_mode


def _starts_with_command_token(content: str, prefix: str) -> bool:
    normalized = (content or "").strip()
    normalized_prefix = (prefix or "").strip()
    if not normalized or not normalized_prefix:
        return False
    lowered = normalized.lower()
    lowered_prefix = normalized_prefix.lower()
    return bool(
        lowered == lowered_prefix
        or (
            lowered.startswith(lowered_prefix)
            and len(normalized) > len(normalized_prefix)
            and normalized[len(normalized_prefix)].isspace()
        )
    )


def parse_command(
    *,
    content: str,
    prefix: str,
    index_command_prefix: str,
    heavy_prefix: str = "/heavy",
) -> ParsedCommand:
    normalized = (content or "").strip()
    if not normalized:
        return ParsedCommand(kind="none")

    prefix_value = prefix.strip().lower()
    lowered = normalized.lower()
    if lowered.startswith(index_command_prefix.lower()):
        return ParsedCommand(kind="build_index", invocation="maintenance")
    if lowered.startswith(f"{prefix_value} eval"):
        return ParsedCommand(kind="eval", invocation="maintenance")
    if lowered.startswith(f"{prefix_value} stop"):
        return ParsedCommand(kind="stop", invocation="maintenance")

    if lowered.startswith(prefix.lower()):
        query = normalized[len(prefix) :].strip()
        query, fast, heavy = strip_chat_mode_prefixes(
            query,
            heavy_prefix=heavy_prefix,
        )
        return ParsedCommand(
            kind="chat",
            payload=query,
            force_fast_mode=fast,
            force_heavy_mode=heavy,
            invocation="prefix",
        )

    return ParsedCommand(kind="none")


def parse_message_command(
    *,
    content: str,
    prefix: str,
    index_command_prefix: str,
    heavy_prefix: str = "/heavy",
    is_special_channel: bool = False,
    is_direct_message: bool = False,
    bot_mention_prefixes: Sequence[str] = (),
) -> ParsedCommand:
    parsed = parse_command(
        content=content,
        prefix=prefix,
        index_command_prefix=index_command_prefix,
        heavy_prefix=heavy_prefix,
    )
    if parsed.kind != "none":
        return parsed

    normalized = (content or "").strip()
    if not normalized:
        return ParsedCommand(kind="none")

    for mention_prefix in bot_mention_prefixes:
        if not normalized.startswith(mention_prefix):
            continue
        query = normalized[len(mention_prefix) :].strip()
        if _starts_with_command_token(query, prefix):
            query = query[len(prefix) :].strip()
        query, fast, heavy = strip_chat_mode_prefixes(
            query,
            heavy_prefix=heavy_prefix,
        )
        return ParsedCommand(
            kind="chat",
            payload=query,
            force_fast_mode=fast,
            force_heavy_mode=heavy,
            invocation="mention",
        )

    if is_special_channel:
        direct_heavy = _starts_with_command_token(normalized, heavy_prefix)
        query = (
            normalized[len(heavy_prefix) :].strip()
            if direct_heavy
            else normalized
        )
        query, fast, _ = strip_chat_mode_prefixes(
            query,
            heavy_prefix=heavy_prefix,
            allow_heavy=False,
        )
        return ParsedCommand(
            kind="chat",
            payload=query,
            force_fast_mode=fast,
            force_heavy_mode=direct_heavy,
            invocation="special_channel",
        )

    if is_direct_message:
        query, fast, _ = strip_chat_mode_prefixes(
            normalized,
            heavy_prefix=heavy_prefix,
            allow_heavy=False,
        )
        return ParsedCommand(
            kind="chat",
            payload=query,
            force_fast_mode=fast,
            invocation="direct_message",
        )

    return ParsedCommand(kind="none")


def _normalize_subcommand(value: str) -> str:
    normalized = (value or "").strip().lower()
    return normalized.replace("_", "-")


def _as_option_nodes(value: object) -> tuple[Mapping[str, object], ...]:
    if not isinstance(value, list):
        return tuple()
    nodes: list[Mapping[str, object]] = []
    for item in value:
        if isinstance(item, Mapping):
            nodes.append(item)
    return tuple(nodes)


def _extract_subcommand_node(
    options: tuple[Mapping[str, object], ...],
) -> tuple[str, tuple[Mapping[str, object], ...]]:
    current_options = options
    latest_name = ""
    latest_options: tuple[Mapping[str, object], ...] = tuple()
    while current_options:
        subcommand_node: Mapping[str, object] | None = None
        for node in current_options:
            option_type = node.get("type")
            if option_type in (1, 2):  # SUB_COMMAND / SUB_COMMAND_GROUP
                subcommand_node = node
                break
        if subcommand_node is None:
            break
        latest_name = str(subcommand_node.get("name") or "").strip()
        latest_options = _as_option_nodes(subcommand_node.get("options"))
        current_options = latest_options
    return latest_name, latest_options


def _extract_query_options(
    options: tuple[Mapping[str, object], ...],
    *,
    heavy_prefix: str,
) -> tuple[str, bool, bool]:
    query_value = ""
    fast = False
    heavy = False
    for node in options:
        name = str(node.get("name") or "").strip().lower()
        value = node.get("value")
        if name in {"query", "text", "message"} and isinstance(value, str):
            query_value = value.strip()
        elif name == "fast":
            if isinstance(value, bool):
                fast = value
            elif isinstance(value, str):
                fast = value.strip().lower() in {"1", "true", "yes", "on"}
        elif name == "heavy":
            if isinstance(value, bool):
                heavy = value
            elif isinstance(value, str):
                heavy = value.strip().lower() in {"1", "true", "yes", "on"}
    query_value, prefixed_fast, prefixed_heavy = strip_chat_mode_prefixes(
        query_value,
        heavy_prefix=heavy_prefix,
    )
    return query_value, (fast or prefixed_fast), (heavy or prefixed_heavy)


def parse_interaction_command(
    *,
    name: str,
    options: object,
    heavy_prefix: str = "/heavy",
) -> ParsedCommand:
    if (name or "").strip().lower() != "ai":
        return ParsedCommand(kind="none")

    option_nodes = _as_option_nodes(options)
    subcommand_name, subcommand_options = _extract_subcommand_node(option_nodes)
    normalized_subcommand = _normalize_subcommand(subcommand_name)

    if not normalized_subcommand:
        for node in option_nodes:
            option_name = str(node.get("name") or "").strip().lower()
            option_value = node.get("value")
            if option_name in {"command", "action"} and isinstance(option_value, str):
                normalized_subcommand = _normalize_subcommand(option_value)
                break

    if normalized_subcommand == "build-index":
        return ParsedCommand(kind="build_index", invocation="maintenance")
    if normalized_subcommand == "eval":
        return ParsedCommand(kind="eval", invocation="maintenance")
    if normalized_subcommand == "stop":
        return ParsedCommand(kind="stop", invocation="maintenance")

    query, force_fast_mode, force_heavy_mode = _extract_query_options(
        subcommand_options or option_nodes,
        heavy_prefix=heavy_prefix,
    )
    if query:
        return ParsedCommand(
            kind="chat",
            payload=query,
            force_fast_mode=force_fast_mode,
            force_heavy_mode=force_heavy_mode,
            invocation="slash",
        )
    return ParsedCommand(kind="none")
