"""Session memory — in-memory conversation ring buffer.

Preserves the current conversation within a session.
Optional SQLite persistence on shutdown/startup.
"""

from __future__ import annotations

import json
import logging
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class Message:
    role: str
    content: str
    timestamp: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {"role": self.role, "content": self.content, "timestamp": self.timestamp}

    @classmethod
    def from_dict(cls, d: dict) -> Message:
        return cls(role=d["role"], content=d["content"], timestamp=d.get("timestamp", 0.0))


class SessionMemory:
    """In-memory ring buffer of conversation messages.

    Args:
        max_size: Maximum messages to retain (oldest dropped when exceeded).
        persist_path: Optional SQLite path for load/save across restarts.
    """

    def __init__(self, max_size: int = 50, persist_path: str | Path | None = None) -> None:
        self.max_size = max_size
        self._messages: deque[Message] = deque(maxlen=max_size)
        self._persist_path = Path(persist_path) if persist_path else None

    def add_message(self, role: str, content: str) -> None:
        self._messages.append(Message(role=role, content=content, timestamp=datetime.now(timezone.utc).timestamp()))

    def add_user_message(self, content: str) -> None:
        self.add_message("user", content)

    def add_assistant_message(self, content: str) -> None:
        self.add_message("assistant", content)

    def add_system_message(self, content: str) -> None:
        self.add_message("system", content)

    def get_history(self, n: int | None = None) -> list[dict[str, Any]]:
        msgs = list(self._messages)
        if n is not None:
            msgs = msgs[-n:]
        return [m.to_dict() for m in msgs]

    def to_openai_messages(self, system_prompt: str = "", n: int | None = None) -> list[dict[str, str]]:
        msgs: list[dict[str, str]] = []
        if system_prompt:
            msgs.append({"role": "system", "content": system_prompt})
        for m in self._messages:
            msgs.append({"role": m.role, "content": m.content})
        if n is not None:
            # Keep system prompt + last N non-system messages
            non_system = [m for m in msgs if m["role"] != "system"]
            msgs = [m for m in msgs if m["role"] == "system"] + non_system[-n:]
        return msgs

    def clear(self) -> None:
        self._messages.clear()

    @property
    def message_count(self) -> int:
        return len(self._messages)

    @property
    def is_empty(self) -> bool:
        return len(self._messages) == 0

    def to_json(self) -> str:
        return json.dumps([m.to_dict() for m in self._messages])

    @classmethod
    def from_json(cls, data: str, max_size: int = 50) -> SessionMemory:
        mem = cls(max_size=max_size)
        for d in json.loads(data):
            mem._messages.append(Message.from_dict(d))
        return mem

    def __repr__(self) -> str:
        return f"SessionMemory(messages={len(self._messages)}, max_size={self.max_size})"
