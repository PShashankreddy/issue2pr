"""Command-line entry point: run the agent on a local workspace folder."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from swe_agent.agent.loop import AgentLimits, AgentLoop
from swe_agent.config import get_settings
from swe_agent.llm.base import LLMResponse, ToolCall
from swe_agent.llm.fake import ScriptedClient
from swe_agent.tools.fs_tools import Workspace
from swe_agent.tools.registry import ToolRegistry, build_fs_tools

DEMO_TASK = "Fix the bug in calc.py so that add() returns the sum of its arguments."
DEMO_FILE = "def add(a, b):\n    return a - b  # BUG\n"
DEMO_TEST = "from calc import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n"


def _tc(name: str, **args) -> LLMResponse:
    return LLMResponse(tool_calls=[ToolCall(name=name, args=args, id=name)])


def _demo_client(with_sandbox: bool) -> ScriptedClient:
    steps = [_tc("list_files"), _tc("read_file", path="calc.py")]
    if with_sandbox:
        steps.append(_tc("run_tests"))  # fails: the bug is still there
    steps.append(_tc("edit_file", path="calc.py", old_str="return a - b  # BUG", new_str="return a + b"))
    if with_sandbox:
        steps.append(_tc("run_tests"))  # passes
    steps.append(_tc("finish", summary="Changed add() in calc.py to return a + b."))
    return ScriptedClient(steps)


def _demo_blueprint_client() -> ScriptedClient:
    """First attempt is deliberately wrong, so you can watch the repair loop work."""
    return ScriptedClient([
        # implement: wrong fix
        _tc("read_file", path="calc.py"),
        _tc("edit_file", path="calc.py", old_str="return a - b  # BUG", new_str="return a * b"),
        _tc("finish", summary="Changed add() to multiply."),
        # repair 1: sees the failing test output and corrects it
        _tc("edit_file", path="calc.py", old_str="return a * b", new_str="return a + b"),
        _tc("finish", summary="add() now returns a + b; the failing test passes."),
    ])


def _print_report(res) -> None:
    print("\n" + "=" * 60)
    print(f"RESULT: {res.status.upper()}   agent steps: {res.agent_steps}   tokens: {res.total_tokens}")
    print(f"summary: {res.summary}")
    for kind, files in res.changed_files.items():
        if files:
            print(f"  {kind}: {', '.join(files)}")
    for w in res.warnings:
        print(f"  WARNING: {w}")
    print("steps:")
    for s in res.steps:
        print(f"  - {s.name:<12} {s.outcome:<14} {s.seconds:.1f}s")
    if res.status != "passed" and res.final_test_output:
        print("\nlast test output:\n" + res.final_test_output[-1500:])


def main() -> None:
    ap = argparse.ArgumentParser(description="swe-agent")
    ap.add_argument("--client", choices=["fake", "gemini"], default="fake")
    ap.add_argument("--task", default=None)
    ap.add_argument("--workspace", default="workspace")
    ap.add_argument("--max-iterations", type=int, default=20)
    ap.add_argument("--sandbox", action="store_true",
                    help="give the agent run_command/run_tests inside a Docker container")
    ap.add_argument("--blueprint", action="store_true",
                    help="run the full blueprint: baseline, implement, verify, repair (needs --sandbox)")
    ap.add_argument("--max-repairs", type=int, default=3)
    args = ap.parse_args()

    if args.blueprint and not args.sandbox:
        ap.error("--blueprint needs --sandbox")

    ws_path = Path(args.workspace)
    ws_path.mkdir(parents=True, exist_ok=True)
    workspace = Workspace(ws_path)
    tools = build_fs_tools(workspace)

    sb = None
    if args.sandbox:
        from swe_agent.sandbox.docker_sandbox import DockerSandbox
        from swe_agent.tools.sandbox_tools import build_sandbox_tools

        if not DockerSandbox.docker_available():
            sys.exit("Docker is not available. Install/start Docker Desktop and retry.")
        sb = DockerSandbox(ws_path, timeout=120)
        print(f"Preparing sandbox image '{sb.image}' (first build can take a minute)...")
        sb.ensure_image()
        tools += build_sandbox_tools(sb)

    if args.client == "fake":
        # The fake demo resets the workspace so it always starts with the bug.
        (ws_path / "calc.py").write_text(DEMO_FILE, encoding="utf-8")
        if args.sandbox:
            (ws_path / "test_calc.py").write_text(DEMO_TEST, encoding="utf-8")
        client = _demo_blueprint_client() if args.blueprint else _demo_client(args.sandbox)
        task = args.task or DEMO_TASK
    else:
        from swe_agent.llm.gemini import GeminiClient

        s = get_settings()
        client = GeminiClient(api_key=s.gemini_api_key, model=s.gemini_model)
        if not args.task:
            ap.error("--task is required with --client gemini")
        task = args.task

    if args.blueprint:
        from swe_agent.blueprint.blueprint import Blueprint, BlueprintConfig

        cfg = BlueprintConfig(max_repair_attempts=args.max_repairs,
                              agent_max_iterations=args.max_iterations)
        _print_report(Blueprint(client, workspace, sb, cfg, on_event=print).run(task))
        return

    loop = AgentLoop(client, ToolRegistry(tools), AgentLimits(max_iterations=args.max_iterations),
                     on_event=print)
    res = loop.run(task)
    print(f"\nstatus={res.status} iterations={res.iterations} tokens={res.total_tokens}")
    print(f"summary: {res.summary}")


if __name__ == "__main__":
    main()
