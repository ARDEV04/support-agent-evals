from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

ACTIONS = ("answer", "tool_calls", "clarify", "abstain", "escalate")


@dataclass
class Response:
    action: str
    text: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    retrieved: list[str] = field(default_factory=list)  # article ids, best first
    sources: list[str] = field(default_factory=list)  # article ids the answer cites
    error: str | None = None


class Agent(Protocol):
    name: str

    def respond(self, query: str) -> Response: ...
