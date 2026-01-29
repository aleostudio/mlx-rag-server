from __future__ import annotations
import threading
import time
from dataclasses import dataclass, field
from typing import Literal

Role = Literal["system", "user", "assistant"]

@dataclass(slots=True)
class Message:
    role: Role
    content: str
    ts: float = field(default_factory=time.time)

class ConversationMemory:

    def __init__(self, max_messages: int = 24):
        self._lock: threading.Lock = threading.Lock()
        self._max_messages = max_messages
        self._store: dict[str, list[Message]] = {}

    def get(self, user_id: str) -> list[Message]:
        with self._lock:
            return list(self._store.get(user_id, []))

    def append(self, user_id: str, role: Role, content: str) -> None:
        with self._lock:
            msgs = self._store.setdefault(user_id, [])
            msgs.append(Message(role=role, content=content))
            if len(msgs) > self._max_messages:
                self._store[user_id] = msgs[-self._max_messages :]

    def reset(self, user_id: str) -> None:
        with self._lock:
            self._store[user_id] = []
