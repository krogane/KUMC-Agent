from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Mapping

from kumc_agent.domain.models.chunk import Chunk

DISCORD_STATE_KINDS = ("events", "roles", "channels", "members", "reactions")


@dataclass(frozen=True)
class DiscordStateQuery:
    kind: str
    operation: str = "list"
    guild: str = ""
    target: str = ""
    role: str = ""
    member: str = ""
    channel: str = ""
    message: str = ""
    emoji: str = ""
    channel_type: str = ""
    bot: str = "all"
    start_date: str = ""
    end_date: str = ""
    page: int = 1

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> DiscordStateQuery:
        if value.get("kind") not in DISCORD_STATE_KINDS:
            raise ValueError("Unknown Discord state kind")
        payload = {}
        for field in fields(cls):
            if field.name == "page":
                raw = value.get("page", 1)
                if not isinstance(raw, int) or isinstance(raw, bool) or raw < 1:
                    raise ValueError("Discord page must be a positive integer")
                payload[field.name] = raw
            else:
                raw = value.get(field.name, field.default)
                if not isinstance(raw, str) or len(raw) > 1000:
                    raise ValueError("Discord selector must be a short string")
                payload[field.name] = raw.strip()
        if payload["operation"] not in {"list", "detail", "count"}:
            raise ValueError("Unknown Discord state operation")
        if payload["bot"] not in {"all", "humans", "bots"}:
            raise ValueError("Unknown Discord bot filter")
        return cls(**payload)

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def discord_query_schema() -> dict[str, object]:
    properties = {
        field.name: {"type": "string"} for field in fields(DiscordStateQuery)
    }
    properties["kind"] = {"type": "string", "enum": list(DISCORD_STATE_KINDS)}
    properties["operation"] = {"type": "string", "enum": ["list", "detail", "count"]}
    properties["bot"] = {"type": "string", "enum": ["all", "humans", "bots"]}
    properties["page"] = {"type": "integer", "minimum": 1}
    return {"type": "array", "maxItems": 5, "items": {
        "type": "object", "properties": properties,
        "required": list(properties), "additionalProperties": False,
    }}


@dataclass(frozen=True)
class DiscordStateResult:
    chunks: tuple[Chunk, ...] = ()
    instruction: str = ""
