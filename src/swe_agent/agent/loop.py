"""The agent loop: model -> tool calls -> results -> model, with hard limits."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

from swe_agent.llm.base import LLMClient, Message, ToolSpec
from swe_agent.tools.registry import ToolRegistry

SYSTEM_PROMPT = """You are an autonomous software engineer working inside a code workspace.
Complete the user's task using the tools. Rules:
- Explore first: list_files and search_code, then read_file before you edit anything.
- Make the smallest change that solves the task. Do not touch unrelated code.
- edit_file needs old_str copied exactly from read_file output (without line numbers).
- If run_tests or run_command is available, run the tests after editing and fix any failures
  before finishing. Never claim success without a passing test run.
- When the task is complete, call finish with a short summary of what you changed.
- If a tool returns an ERROR, read it, fix your call, and try again."""

FINISH_SPEC = ToolSpec(
    name="finish",
    description="Call when the task is complete. Provide a short summary of the changes.",
    parameters={
        "type": "object",
        "properties": {"summary": {"type": "string", "description": "What you changed and why"}},
        "required": ["summary"],
    },
)

MAX_TOOL_OUTPUT_CHARS = 20_000


@dataclass
class AgentLimits:
    max_iterations: int = 20
    max_tokens: int = 200_000
    timeout_seconds: float = 300.0


@dataclass
class AgentResult:
    status: str  # finished | max_iterations | token_budget | timeout | no_tool_call | error
    summary: str
    iterations: int
    total_tokens: int
    messages: list[Message] = field(default_factory=list)


class AgentLoop:
    def __init__(
        self,
        client: LLMClient,
        registry: ToolRegistry,
        limits: AgentLimits | None = None,
        system_prompt: str = SYSTEM_PROMPT,
        on_event: Callable[[str], None] | None = None,
    ):
        self.client = client
        self.registry = registry
        self.limits = limits or AgentLimits()
        self.system_prompt = system_prompt
        self.on_event = on_event or (lambda _msg: None)

    def run(self, task: str) -> AgentResult:
        lim = self.limits
        messages = [Message(role="user", content=task)]
        tools = self.registry.specs() + [FINISH_SPEC]
        started = time.monotonic()
        tokens = 0
        nudged = False

        def result(status: str, summary: str, it: int) -> AgentResult:
            return AgentResult(status, summary, it, tokens, messages)

        for it in range(1, lim.max_iterations + 1):
            if time.monotonic() - started > lim.timeout_seconds:
                return result("timeout", "Wall-clock timeout reached.", it - 1)
            if tokens >= lim.max_tokens:
                return result("token_budget", "Token budget exhausted.", it - 1)

            try:
                resp = self.client.chat(self.system_prompt, messages, tools)
            except Exception as e:
                return result("error", f"LLM call failed: {type(e).__name__}: {e}", it)
            tokens += resp.input_tokens + resp.output_tokens
            messages.append(
                Message(role="assistant", content=resp.text, tool_calls=resp.tool_calls, raw=resp.raw)
            )
            if resp.text:
                self.on_event(f"[{it}] model: {resp.text.strip()[:300]}")

            if not resp.tool_calls:
                if not nudged:
                    nudged = True
                    messages.append(Message(
                        role="user",
                        content="You must respond with a tool call. If the task is done, call finish.",
                    ))
                    continue
                return result("no_tool_call", resp.text, it)

            for tc in resp.tool_calls:
                if tc.name == "finish":
                    summary = str(tc.args.get("summary", ""))
                    self.on_event(f"[{it}] finish: {summary}")
                    return result("finished", summary, it)
                self.on_event(f"[{it}] tool: {tc.name}({tc.args})")
                out = self.registry.execute(tc.name, tc.args)
                if len(out) > MAX_TOOL_OUTPUT_CHARS:
                    out = out[:MAX_TOOL_OUTPUT_CHARS] + "\n... [output truncated]"
                self.on_event(f"[{it}]   -> {out[:200].splitlines()[0] if out else ''}")
                messages.append(Message(role="tool", content=out, tool_call_id=tc.id, tool_name=tc.name))

        return result("max_iterations", "Iteration limit reached.", lim.max_iterations)
