"""Gemini adapter (google-genai SDK) using native function calling.

NOTE: written against the documented google-genai API but not exercised live
during development. If it errors on your machine, send the traceback.
"""
from __future__ import annotations

import time
import uuid
from typing import Any

from swe_agent.llm.base import LLMResponse, Message, ToolCall, ToolSpec

RETRYABLE_CODES = {429, 500, 502, 503, 504}


def _to_gemini_schema(schema: Any) -> Any:
    """Convert a JSON schema to the upper-case type names Gemini expects."""
    if isinstance(schema, dict):
        return {
            k: (v.upper() if k == "type" and isinstance(v, str) else _to_gemini_schema(v))
            for k, v in schema.items()
        }
    if isinstance(schema, list):
        return [_to_gemini_schema(v) for v in schema]
    return schema


class GeminiClient:
    def __init__(self, api_key: str, model: str, max_retries: int = 5):
        from google import genai  # imported lazily so tests don't need a key

        if not api_key:
            raise ValueError("GEMINI_API_KEY is not set (put it in your .env file)")
        self._client = genai.Client(api_key=api_key)
        self.model = model
        self.max_retries = max_retries

    # ---- conversion: neutral messages -> Gemini contents -------------------
    def _to_contents(self, messages: list[Message]) -> list[Any]:
        from google.genai import types

        contents: list[Any] = []
        last_was_tool_results = False
        for m in messages:
            if m.role == "user":
                contents.append(types.Content(role="user", parts=[types.Part(text=m.content)]))
                last_was_tool_results = False
            elif m.role == "assistant":
                if m.raw is not None:
                    contents.append(m.raw)  # replay exactly (keeps thought signatures)
                else:
                    parts = []
                    if m.content:
                        parts.append(types.Part(text=m.content))
                    for tc in m.tool_calls:
                        parts.append(types.Part.from_function_call(name=tc.name, args=tc.args))
                    contents.append(types.Content(role="model", parts=parts))
                last_was_tool_results = False
            elif m.role == "tool":
                part = types.Part.from_function_response(
                    name=m.tool_name, response={"result": m.content}
                )
                if last_was_tool_results:
                    contents[-1].parts.append(part)  # all results for one turn go together
                else:
                    contents.append(types.Content(role="user", parts=[part]))
                last_was_tool_results = True
            else:
                raise ValueError(f"Unknown message role: {m.role}")
        return contents

    # ---- API call ----------------------------------------------------------
    def _generate_with_retry(self, contents: list[Any], config: Any) -> Any:
        delay = 2.0
        for attempt in range(self.max_retries + 1):
            try:
                return self._client.models.generate_content(
                    model=self.model, contents=contents, config=config
                )
            except Exception as e:  # SDK raises ClientError/ServerError with .code
                code = getattr(e, "code", None)
                if code in RETRYABLE_CODES and attempt < self.max_retries:
                    time.sleep(delay)
                    delay = min(delay * 2, 60)
                    continue
                raise

    def chat(
        self, system: str, messages: list[Message], tools: list[ToolSpec]
    ) -> LLMResponse:
        from google.genai import types

        decls = [
            types.FunctionDeclaration(
                name=t.name,
                description=t.description,
                parameters=_to_gemini_schema(t.parameters),
            )
            for t in tools
        ]
        config = types.GenerateContentConfig(
            system_instruction=system,
            tools=[types.Tool(function_declarations=decls)] if decls else None,
            # We run the loop ourselves; don't let the SDK auto-execute tools.
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        resp = self._generate_with_retry(self._to_contents(messages), config)

        usage = getattr(resp, "usage_metadata", None)
        in_tok = (getattr(usage, "prompt_token_count", 0) or 0) if usage else 0
        out_tok = (getattr(usage, "candidates_token_count", 0) or 0) if usage else 0

        text_parts: list[str] = []
        calls: list[ToolCall] = []
        content = None
        if resp.candidates:
            content = resp.candidates[0].content
        if content is not None and content.parts:
            for p in content.parts:
                if getattr(p, "function_call", None):
                    fc = p.function_call
                    calls.append(
                        ToolCall(
                            name=fc.name,
                            args=dict(fc.args or {}),
                            id=f"call_{uuid.uuid4().hex[:8]}",
                        )
                    )
                elif getattr(p, "text", None):
                    text_parts.append(p.text)

        return LLMResponse(
            text="".join(text_parts),
            tool_calls=calls,
            input_tokens=in_tok,
            output_tokens=out_tok,
            raw=content,
        )
