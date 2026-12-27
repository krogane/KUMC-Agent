from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class AccessContext:
    """Authenticated caller information propagated to every retrieval path."""

    user_id: str = ""
    guild_id: str = ""
    channel_id: str = ""
    thread_id: str = ""
    role_ids: tuple[str, ...] = tuple()
    is_admin: bool = False

    def as_dict(self) -> dict[str, object]:
        return {
            "user_id": self.user_id,
            "guild_id": self.guild_id,
            "channel_id": self.channel_id,
            "thread_id": self.thread_id,
            "role_ids": list(self.role_ids),
            "is_admin": self.is_admin,
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, object] | None) -> AccessContext:
        payload = value or {}
        raw_roles = payload.get("role_ids")
        if isinstance(raw_roles, (list, tuple)):
            role_ids = tuple(
                dict.fromkeys(
                    str(role_id).strip()
                    for role_id in raw_roles
                    if str(role_id).strip()
                )
            )
        else:
            role_ids = tuple()
        return cls(
            user_id=str(payload.get("user_id") or "").strip(),
            guild_id=str(payload.get("guild_id") or "").strip(),
            channel_id=str(payload.get("channel_id") or "").strip(),
            thread_id=str(payload.get("thread_id") or "").strip(),
            role_ids=role_ids,
            is_admin=payload.get("is_admin") is True,
        )

    @classmethod
    def trusted_local(cls, *, principal: str = "local-cli") -> AccessContext:
        return cls(user_id=principal, is_admin=True)
