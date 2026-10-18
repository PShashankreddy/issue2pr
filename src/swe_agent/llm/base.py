"""Provider-neutral types and the LLMClient interface.

The agent loop only knows about these types. Each provider (Gemini, Ollama, ...)
gets one adapter that translates to and from them.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class ToolSpec:
    """Describes a tool to the model. `parameters` is a JSON-schema object."""

    name: str
    description: str
    parameters: dict[str, Any]


@dataclass
class ToolCall:
    name: str
    args: dict[str, Any]
    id: str = ""


@dataclass
class Message:
    """One entry in the conversation.

    role: "user" | "assistant" | "tool"
    `raw` lets an adapter keep the provider's original object (needed by some
    providers to replay a turn exactly, e.g. Gemini thought signatures).
    """

    role: str
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str = ""
    tool_name: str = ""
    raw: Any = None


@dataclass
class LLMResponse:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    raw: Any = None


class LLMClient(Protocol):
    def chat(
        self, system: str, messages: list[Message], tools: list[ToolSpec]
    ) -> LLMResponse: ...
