from swe_agent.agent.loop import AgentLimits, AgentLoop
from swe_agent.llm.base import LLMResponse, ToolCall
from swe_agent.llm.fake import ScriptedClient
from swe_agent.tools.fs_tools import Workspace
from swe_agent.tools.registry import build_fs_registry


def call(name, **args):
    return LLMResponse(tool_calls=[ToolCall(name=name, args=args, id=name)], input_tokens=10, output_tokens=5)


def make(tmp_path, responses, **limits):
    (tmp_path / "calc.py").write_text("def add(a, b):\n    return a - b  # BUG\n")
    reg = build_fs_registry(Workspace(tmp_path))
    client = ScriptedClient(responses)
    return AgentLoop(client, reg, AgentLimits(**limits)), client


def test_full_fix_run(tmp_path):
    loop, _ = make(tmp_path, [
        call("read_file", path="calc.py"),
        call("edit_file", path="calc.py", old_str="a - b  # BUG", new_str="a + b"),
        call("finish", summary="fixed"),
    ])
    res = loop.run("fix add")
    assert res.status == "finished" and res.summary == "fixed" and res.iterations == 3
    assert res.total_tokens == 45
    assert "a + b" in (tmp_path / "calc.py").read_text()


def test_tool_error_is_fed_back(tmp_path):
    loop, client = make(tmp_path, [
        call("read_file", path="missing.py"),
        call("finish", summary="gave up"),
    ])
    loop.run("x")
    last_tool_msg = [m for m in client.calls[-1] if m.role == "tool"][-1]
    assert last_tool_msg.content.startswith("ERROR")


def test_max_iterations(tmp_path):
    loop, _ = make(tmp_path, [call("list_files") for _ in range(10)], max_iterations=3)
    res = loop.run("x")
    assert res.status == "max_iterations" and res.iterations == 3


def test_token_budget(tmp_path):
    loop, _ = make(tmp_path, [call("list_files") for _ in range(10)], max_tokens=20)
    res = loop.run("x")
    assert res.status == "token_budget"


def test_timeout(tmp_path):
    loop, _ = make(tmp_path, [call("list_files")], timeout_seconds=-1)
    assert loop.run("x").status == "timeout"


def test_text_only_gets_one_nudge_then_stops(tmp_path):
    loop, client = make(tmp_path, [LLMResponse(text="hi"), LLMResponse(text="still hi")])
    res = loop.run("x")
    assert res.status == "no_tool_call" and len(client.calls) == 2


def test_nudge_can_recover(tmp_path):
    loop, _ = make(tmp_path, [LLMResponse(text="hmm"), call("finish", summary="ok")])
    assert loop.run("x").status == "finished"


def test_llm_failure_is_reported_not_raised(tmp_path):
    loop, _ = make(tmp_path, [])  # empty script -> RuntimeError inside chat()
    res = loop.run("x")
    assert res.status == "error"
