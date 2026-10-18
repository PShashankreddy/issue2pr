"""A scripted model for offline development and tests."""
from __future__ import annotations

from swe_agent.llm.base import LLMResponse, Message, ToolSpec


class ScriptedClient:
    """Returns pre-written responses in order, one per chat() call."""

    def __init__(self, responses: list[LLMResponse]):
        self._responses = list(responses)
        self.calls: list[list[Message]] = []

    def chat(
        self, system: str, messages: list[Message], tools: list[ToolSpec]
    ) -> LLMResponse:
        self.calls.append(list(messages))
        if not self._responses:
            raise RuntimeError("ScriptedClient ran out of scripted responses")
        return self._responses.pop(0)
