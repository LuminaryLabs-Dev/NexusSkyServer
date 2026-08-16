from __future__ import annotations

import asyncio
import secrets
import time
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class SessionMemory:
    topic: str | None = None
    intent: str | None = None
    desired_style: str | None = None
    last_output: str | None = None

    def to_dict(self) -> dict[str, str | None]:
        return asdict(self)


@dataclass(slots=True)
class SessionRecord:
    id: str
    created_at: float
    expires_at: float
    ttl_seconds: int
    messages: list[dict[str, str]] = field(default_factory=list)
    memory: SessionMemory = field(default_factory=SessionMemory)
    last_route: str | None = None
    last_harness: str | None = None

    def public(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "created_at": self.created_at,
            "expires_at": self.expires_at,
            "message_count": len(self.messages),
            "memory": self.memory.to_dict(),
            "last_route": self.last_route,
            "last_harness": self.last_harness,
        }


class SessionStore:
    """Ephemeral in-memory conversational state with sliding TTL."""

    def __init__(
        self,
        ttl_seconds: int = 1800,
        history_messages: int = 6,
        history_chars: int = 4000,
    ) -> None:
        self.ttl_seconds = ttl_seconds
        self.history_messages = history_messages
        self.history_chars = history_chars
        self._sessions: dict[str, SessionRecord] = {}
        self._lock = asyncio.Lock()

    async def create(self, desired_style: str | None = None) -> SessionRecord:
        now = time.time()
        record = SessionRecord(
            id=f"nxs_{secrets.token_urlsafe(12)}",
            created_at=now,
            expires_at=now + self.ttl_seconds,
            ttl_seconds=self.ttl_seconds,
        )
        record.memory.desired_style = desired_style
        async with self._lock:
            self._prune_locked(now)
            self._sessions[record.id] = record
        return record

    async def get(self, session_id: str) -> SessionRecord | None:
        now = time.time()
        async with self._lock:
            self._prune_locked(now)
            return self._sessions.get(session_id)

    async def delete(self, session_id: str) -> bool:
        async with self._lock:
            return self._sessions.pop(session_id, None) is not None

    async def context(self, session_id: str) -> tuple[list[dict[str, str]], dict[str, str | None]]:
        now = time.time()
        async with self._lock:
            self._prune_locked(now)
            record = self._sessions.get(session_id)
            if record is None:
                raise KeyError(session_id)
            record.expires_at = now + record.ttl_seconds
            history = [dict(item) for item in record.messages[-self.history_messages :]]
            total = 0
            compact: list[dict[str, str]] = []
            for item in reversed(history):
                text = item.get("content", "")
                if total + len(text) > self.history_chars:
                    remaining = max(0, self.history_chars - total)
                    if remaining:
                        compact.append({"role": item["role"], "content": text[-remaining:]})
                    break
                compact.append(item)
                total += len(text)
            compact.reverse()
            return compact, record.memory.to_dict()

    async def append_exchange(
        self,
        session_id: str,
        user_text: str,
        assistant_text: str,
        route: str,
        harness: str,
        intent: str | None = None,
    ) -> SessionRecord:
        now = time.time()
        async with self._lock:
            self._prune_locked(now)
            record = self._sessions.get(session_id)
            if record is None:
                raise KeyError(session_id)
            record.messages.extend(
                [
                    {"role": "user", "content": user_text},
                    {"role": "assistant", "content": assistant_text},
                ]
            )
            record.messages = record.messages[-self.history_messages :]
            record.last_route = route
            record.last_harness = harness
            if intent:
                record.memory.intent = intent[:500]
            record.memory.last_output = assistant_text[-2000:]
            record.expires_at = now + record.ttl_seconds
            return record

    def _prune_locked(self, now: float) -> None:
        expired = [key for key, value in self._sessions.items() if value.expires_at <= now]
        for key in expired:
            self._sessions.pop(key, None)
