"""The blueprint: deterministic steps wrapped around agent steps.

    baseline tests (code)
        -> implement (agent)
        -> verify: run tests (code, not the model)
        -> pass? done.  fail? -> repair (agent, sees the failure) -> verify ...
        -> capped number of repairs, then stop and hand off to a human

The model never decides whether the work is good. The test run does.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Callable

from swe_agent.agent.loop import AgentLimits, AgentLoop
from swe_agent.llm.base import LLMClient
from swe_agent.sandbox.base import CommandResult, CommandRunner
from swe_agent.tools.fs_tools import Workspace, diff_snapshots
from swe_agent.tools.registry import ToolRegistry, build_fs_tools
from swe_agent.tools.sandbox_tools import build_sandbox_tools

TEST_FILE_RE = re.compile(r"(^|/)(test_[^/]*\.py|[^/]*_test\.py|tests?/.+)$")
MAX_FEEDBACK_CHARS = 6_000


@dataclass
class BlueprintConfig:
    max_repair_attempts: int = 3          # repairs after the first implement attempt
    agent_max_iterations: int = 20        # tool calls allowed per agent step
    total_max_tokens: int = 400_000       # across the whole run
    total_timeout_seconds: float = 900.0  # across the whole run
    test_command: str = "python -m pytest -q -p no:cacheprovider"


@dataclass
class VerifyResult:
    kind: str  # passed | failed | no_tests | error | timeout
    exit_code: int
    output: str

    @property
    def passed(self) -> bool:
        return self.kind == "passed"


@dataclass
class StepRecord:
    name: str
    outcome: str
    tokens: int = 0
    seconds: float = 0.0


@dataclass
class BlueprintResult:
    status: str  # passed | failed | budget_exhausted | error
    summary: str
    agent_steps: int
    total_tokens: int
    changed_files: dict[str, list[str]]
    warnings: list[str]
    final_test_output: str
    steps: list[StepRecord] = field(default_factory=list)


def classify(res: CommandResult) -> str:
    if res.timed_out:
        return "timeout"
    return {0: "passed", 1: "failed", 5: "no_tests"}.get(res.exit_code, "error")


def _tail(text: str, limit: int = MAX_FEEDBACK_CHARS) -> str:
    return text if len(text) <= limit else "... [earlier output cut] ...\n" + text[-limit:]


def _describe_changes(changes: dict[str, list[str]]) -> str:
    parts = [f"{k}: {', '.join(v)}" for k, v in changes.items() if v]
    return "; ".join(parts) if parts else "none"


class Blueprint:
    def __init__(
        self,
        client: LLMClient,
        workspace: Workspace,
        runner: CommandRunner,
        config: BlueprintConfig | None = None,
        on_event: Callable[[str], None] | None = None,
    ):
        self.client = client
        self.ws = workspace
        self.runner = runner
        self.cfg = config or BlueprintConfig()
        self.on_event = on_event or (lambda _m: None)
        self.registry = ToolRegistry(build_fs_tools(workspace) + build_sandbox_tools(runner))

    # ---- deterministic step ------------------------------------------------
    def _run_tests(self) -> VerifyResult:
        res = self.runner.run(self.cfg.test_command)
        return VerifyResult(classify(res), res.exit_code, res.output)

    # ---- prompts -----------------------------------------------------------
    @staticmethod
    def _implement_prompt(task: str, base: VerifyResult) -> str:
        status = {
            "passed": "all tests pass",
            "failed": "some tests FAIL",
            "no_tests": "no tests exist yet",
        }.get(base.kind, f"the test run errored ({base.kind})")
        return (
            f"TASK:\n{task}\n\n"
            f"Baseline before your changes: {status}.\n"
            "Make the change, and add or update tests for it where appropriate. "
            "Do not edit existing tests just to make them pass. The system will run the "
            "full test suite itself after you call finish; you may also run tests yourself."
        )

    def _repair_prompt(self, task: str, v: VerifyResult, changes: dict, attempt: int) -> str:
        if not any(changes.values()):
            why = "You have not changed any files yet."
        elif v.kind == "no_tests":
            why = "No tests were collected. Add tests that cover the change."
        else:
            why = f"The test run result was '{v.kind}' (exit code {v.exit_code})."
        return (
            f"TASK (unchanged):\n{task}\n\n"
            f"Your previous attempt did not pass verification (repair {attempt} of "
            f"{self.cfg.max_repair_attempts}).\n{why}\n"
            f"Files changed so far: {_describe_changes(changes)}\n\n"
            f"Test output:\n{_tail(v.output)}\n\n"
            "Find the cause and fix it. Do not weaken or delete tests to make them pass. "
            "Call finish when done."
        )

    # ---- agent step --------------------------------------------------------
    def _agent_step(self, prompt: str, tokens_used: int, started: float):
        limits = AgentLimits(
            max_iterations=self.cfg.agent_max_iterations,
            max_tokens=self.cfg.total_max_tokens - tokens_used,
            timeout_seconds=self.cfg.total_timeout_seconds - (time.monotonic() - started),
        )
        return AgentLoop(self.client, self.registry, limits, on_event=self.on_event).run(prompt)

    # ---- the run -----------------------------------------------------------
    def run(self, task: str) -> BlueprintResult:
        cfg = self.cfg
        started = time.monotonic()
        tokens = 0
        steps: list[StepRecord] = []
        before = self.ws.snapshot()
        changes: dict[str, list[str]] = diff_snapshots(before, before)
        warnings: list[str] = []

        def result(status: str, summary: str, agent_steps: int, out: str = "") -> BlueprintResult:
            return BlueprintResult(status, summary, agent_steps, tokens, changes, warnings, out, steps)

        self.on_event("== baseline: running tests ==")
        t0 = time.monotonic()
        base = self._run_tests()
        steps.append(StepRecord("baseline", base.kind, 0, time.monotonic() - t0))
        self.on_event(f"baseline: {base.kind}")

        verify = base
        total_agent_steps = 1 + cfg.max_repair_attempts
        for n in range(1, total_agent_steps + 1):
            if tokens >= cfg.total_max_tokens or time.monotonic() - started >= cfg.total_timeout_seconds:
                return result("budget_exhausted", "Token or time budget used up before the tests passed.",
                              n - 1, verify.output)

            name = "implement" if n == 1 else f"repair {n - 1}"
            prompt = (self._implement_prompt(task, base) if n == 1
                      else self._repair_prompt(task, verify, changes, n - 1))
            self.on_event(f"== {name}: agent working ==")
            t0 = time.monotonic()
            agent = self._agent_step(prompt, tokens, started)
            tokens += agent.total_tokens
            steps.append(StepRecord(name, agent.status, agent.total_tokens, time.monotonic() - t0))
            if agent.status == "error":
                return result("error", agent.summary, n, verify.output)

            self.on_event(f"== verify after {name}: running tests ==")
            t0 = time.monotonic()
            verify = self._run_tests()
            changes = diff_snapshots(before, self.ws.snapshot())
            steps.append(StepRecord(f"verify {n}", verify.kind, 0, time.monotonic() - t0))
            self.on_event(f"verify: {verify.kind}; changes: {_describe_changes(changes)}")

            if verify.passed and any(changes.values()):
                warnings = [
                    f"existing test file {kind}: {p}"
                    for kind in ("modified", "deleted")
                    for p in changes[kind]
                    if TEST_FILE_RE.search(p)
                ]
                return result("passed", agent.summary or "Tests pass.", n, verify.output)

        return result(
            "failed",
            f"Not fixed after {total_agent_steps} agent attempts (last verify: {verify.kind}). "
            "Needs human review.",
            total_agent_steps, verify.output,
        )
