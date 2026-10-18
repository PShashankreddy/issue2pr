"""Tools that run inside the Docker sandbox."""
from __future__ import annotations

from swe_agent.llm.base import ToolSpec
from swe_agent.sandbox.docker_sandbox import DockerSandbox
from swe_agent.tools.registry import Tool, _schema


def build_sandbox_tools(sb: DockerSandbox) -> list[Tool]:
    def run_command(command: str) -> str:
        return sb.run(command).format(sb.timeout)

    def run_tests(args: str = "") -> str:
        cmd = f"python -m pytest -q -x -p no:cacheprovider {args}".strip()
        return sb.run(cmd).format(sb.timeout)

    S = lambda d: {"type": "string", "description": d}
    return [
        Tool(
            ToolSpec(
                "run_command",
                "Run a shell command inside an isolated Linux container (no network). "
                "The workspace is mounted at /workspace, which is the working directory.",
                _schema({"command": S("Shell command, e.g. 'python calc.py'")}, ["command"]),
            ),
            run_command,
        ),
        Tool(
            ToolSpec(
                "run_tests",
                "Run the pytest test suite in the sandbox. Stops at the first failure. "
                "Optional args are passed to pytest, e.g. 'tests/test_users.py -k email'.",
                _schema({"args": S("Extra pytest arguments (optional)")}, []),
            ),
            run_tests,
        ),
    ]
